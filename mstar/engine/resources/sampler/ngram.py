"""The n-gram repetition ban: HF's ``NoRepeatNGramLogitsProcessor``, with
Unlimited-OCR's optional window, on per-row device state.

A request's state is its sequence so far, prompt included, as one int32 row: a
ring of its last ``H`` tokens, then its length (``TokenHistory``), which a step
reads and appends to in place through its index row. The kernels find the rows
through their address, held on the device, so a captured step follows them
when they grow. Each step ``ban_ngrams`` sets to -inf, in place, every logit
that would complete an n-gram already inside the row's window, and keeps what
it overwrote; after the draw ``unban_ngrams`` puts those logits back, so the
caller's logits (and the raw log-probs read off them) are unchanged, and
appends the drawn token. Two launches a step, fixed shapes, no host sync: the
same code runs eagerly and inside a captured graph.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl

# candidate n-gram ends a program checks at once; a 128-token window is one tile
_BLOCK = 128


@dataclass
class NGramRows:
    """A step's rows of the n-gram ban, ``[B]`` unless noted."""
    # [1] int64: the address of the sequences, [slots, H + 1] int32 (the ring,
    # position p at p % H, then the length), read when a kernel runs
    base: torch.Tensor
    history: int                  # H
    index: torch.Tensor           # int64, each row's slot; 0 (scratch) appends nothing
    size: torch.Tensor            # int32 n, 0 = no ban
    window: torch.Tensor          # int32, 0 = all H
    exempt: torch.Tensor | None   # [E] int64, never banned


def address_of(seqs: torch.Tensor) -> torch.Tensor:
    """``NGramRows.base`` for ``seqs``, which must outlive the kernels that read it."""
    assert seqs.is_contiguous(), "the kernels step rows by H + 1"
    return torch.tensor([seqs.data_ptr()], dtype=torch.int64, device=seqs.device)


class NGramBan(NamedTuple):
    """What `ban_ngrams` overwrote: row r's first ``ends[r]`` candidates, each
    the id it banned (-1: none) and that id's logit before."""
    ids: torch.Tensor     # [B, H] int32
    saved: torch.Tensor   # [B, H] float32
    ends: torch.Tensor    # [B] int32


@triton.jit
def _ngram_ban_kernel(
    logits_ptr, stride_b, stride_v, base_ptr, index_ptr, size_ptr, window_ptr, exempt_ptr,
    ids_ptr, saved_ptr, ends_ptr, V,
    H: tl.constexpr, NUM_EXEMPT: tl.constexpr, BLOCK: tl.constexpr,
):
    """One row. Its span is its last min(length, H, window or H) tokens; each
    n-gram ending at j inside it whose first n - 1 tokens are the row's last
    n - 1 bans token j. Ids and logits are saved before any is overwritten,
    so a token banned twice is saved as it was. A prompt id past the logits'
    width (a placeholder the head doesn't score) bans nothing."""
    row = tl.program_id(0)
    rows = tl.load(base_ptr).to(tl.pointer_type(tl.int32))
    hist = rows + tl.load(index_ptr + row) * (H + 1)
    n = tl.load(size_ptr + row)
    total = tl.load(hist + H)
    window = tl.load(window_ptr + row)
    span = tl.minimum(total, H)
    span = tl.where(window > 0, tl.minimum(span, window), span)
    first = total - span + n - 1
    ends = tl.where(n > 0, tl.maximum(total - first, 0), 0)
    tl.store(ends_ptr + row, ends)
    ids = ids_ptr + row * H
    saved = saved_ptr + row * H
    logits = logits_ptr + row * stride_b
    lanes = tl.arange(0, BLOCK)
    for start in range(0, ends, BLOCK):
        k = start + lanes
        j = first + k
        alive = k < ends
        # j - 1 - d >= total - span: never below the ring's oldest token
        for d in range(0, n - 1):
            prev = tl.load(hist + (j - 1 - d) % H, mask=alive, other=-1)
            alive = alive & (prev == tl.load(hist + (total - 1 - d) % H))
        tok = tl.load(hist + j % H, mask=alive, other=-1)
        alive = alive & (tok < V)
        for e in tl.static_range(NUM_EXEMPT):
            alive = alive & (tok != tl.load(exempt_ptr + e))
        tl.store(ids + k, tl.where(alive, tok, -1), mask=k < ends)
    tl.debug_barrier()
    for start in range(0, ends, BLOCK):
        k = start + lanes
        tok = tl.load(ids + k, mask=k < ends, other=-1)
        value = tl.load(logits + tok * stride_v, mask=tok >= 0, other=0.0)
        tl.store(saved + k, value.to(tl.float32), mask=k < ends)
    tl.debug_barrier()
    banned = tl.full([BLOCK], float("-inf"), tl.float32).to(logits_ptr.dtype.element_ty)
    for start in range(0, ends, BLOCK):
        k = start + lanes
        tok = tl.load(ids + k, mask=k < ends, other=-1)
        tl.store(logits + tok * stride_v, banned, mask=tok >= 0)


@triton.jit
def _ngram_unban_kernel(
    logits_ptr, stride_b, stride_v, ids_ptr, saved_ptr, ends_ptr,
    base_ptr, index_ptr, size_ptr, sampled_ptr,
    H: tl.constexpr, BLOCK: tl.constexpr,
):
    """One row: its banned logits back, then, if it bans and its draw counts,
    the drawn token onto its ring (never onto the scratch row)."""
    row = tl.program_id(0)
    ends = tl.load(ends_ptr + row)
    logits = logits_ptr + row * stride_b
    lanes = tl.arange(0, BLOCK)
    for start in range(0, ends, BLOCK):
        k = start + lanes
        tok = tl.load(ids_ptr + row * H + k, mask=k < ends, other=-1)
        value = tl.load(saved_ptr + row * H + k, mask=tok >= 0, other=0.0)
        tl.store(logits + tok * stride_v, value.to(logits_ptr.dtype.element_ty), mask=tok >= 0)
    slot = tl.load(index_ptr + row)
    if (tl.load(size_ptr + row) > 0) & (slot > 0):
        hist = tl.load(base_ptr).to(tl.pointer_type(tl.int32)) + slot * (H + 1)
        total = tl.load(hist + H)
        tl.store(hist + total % H, tl.load(sampled_ptr + row).to(tl.int32))
        tl.store(hist + H, total + 1)


@triton.jit
def _ngram_extend_kernel(row_ptr, src_ptr, n, kept, H: tl.constexpr, BLOCK: tl.constexpr):
    """One row: a prompt span of ``n`` tokens, of which ``src`` holds the last
    ``kept``, onto its ring, then the length."""
    total = tl.load(row_ptr + H)
    lanes = tl.arange(0, BLOCK)
    for start in range(0, kept, BLOCK):
        i = start + lanes
        tok = tl.load(src_ptr + i, mask=i < kept)
        tl.store(row_ptr + (total + n - kept + i) % H, tok, mask=i < kept)
    tl.store(row_ptr + H, total + n)


def extend_sequence(row: torch.Tensor, src: torch.Tensor, n: int) -> None:
    """Append a span of ``n`` prompt tokens to one `TokenHistory` row ``[H + 1]``,
    of which ``src`` (int32, on the row's device) holds the last ``min(n, H)``."""
    history = row.numel() - 1
    if row.is_cuda:
        with torch.cuda.device(row.device):
            _ngram_extend_kernel[(1,)](row, src, n, src.numel(), H=history, BLOCK=_BLOCK, num_warps=4)
        return
    count = row[history:]
    at = (count.long() + (n - src.numel()) + torch.arange(src.numel())) % history
    row.index_copy_(0, at, src)
    count.add_(n)


def ban_ngrams(logits: torch.Tensor, rows: NGramRows) -> NGramBan:
    """Set to -inf, in place, each logit of ``logits [B, V]`` that HF's
    ``NoRepeatNGramLogitsProcessor`` would, over each row's window; hand the
    result to `unban_ngrams` after the draw. Graph-safe."""
    batch, history = logits.shape[0], rows.history
    ids = torch.empty((batch, history), dtype=torch.int32, device=logits.device)
    saved = torch.empty((batch, history), dtype=torch.float32, device=logits.device)
    ends = torch.empty(batch, dtype=torch.int32, device=logits.device)
    exempt = rows.exempt
    with torch.cuda.device(logits.device):
        _ngram_ban_kernel[(batch,)](
            logits, logits.stride(0), logits.stride(1), rows.base, rows.index, rows.size, rows.window,
            exempt if exempt is not None else rows.size,  # a placeholder pointer
            ids, saved, ends, logits.shape[1],
            H=history, NUM_EXEMPT=0 if exempt is None else exempt.numel(), BLOCK=_BLOCK, num_warps=4,
        )
    return NGramBan(ids, saved, ends)


def unban_ngrams(logits: torch.Tensor, ban: NGramBan, rows: NGramRows, sampled: torch.Tensor) -> None:
    """Undo ``ban`` on ``logits``, and append each banning row's ``sampled``
    token to its sequence, unless its index is the scratch row. Graph-safe."""
    with torch.cuda.device(logits.device):
        _ngram_unban_kernel[(logits.shape[0],)](
            logits, logits.stride(0), logits.stride(1), ban.ids, ban.saved, ban.ends,
            rows.base, rows.index, rows.size, sampled,
            H=rows.history, BLOCK=_BLOCK, num_warps=4,
        )
