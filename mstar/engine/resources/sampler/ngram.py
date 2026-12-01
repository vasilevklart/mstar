"""The n-gram repetition ban: HF's ``NoRepeatNGramLogitsProcessor``, with
Unlimited-OCR's optional window, on per-row device state.

A row's state is its sequence so far, prompt included, as a ring of its last
``H`` tokens (``TokenHistory``). Each step ``ban_ngrams`` sets to -inf, in place,
every logit that would complete an n-gram already inside the row's window, and
keeps what it overwrote; after the draw ``unban_ngrams`` puts those logits back,
so the caller's logits (and the raw log-probs read off them) are unchanged, and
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
    count: torch.Tensor           # int32, the row's tokens so far
    tokens: torch.Tensor          # [B, H] int32 ring: position p at p % H
    size: torch.Tensor            # int32 n, 0 = no ban
    window: torch.Tensor          # int32, 0 = all H
    exempt: torch.Tensor | None   # [E] int64, never banned


class NGramBan(NamedTuple):
    """What `ban_ngrams` overwrote: row r's first ``ends[r]`` candidates, each
    the id it banned (-1: none) and that id's logit before."""
    ids: torch.Tensor     # [B, H] int32
    saved: torch.Tensor   # [B, H] float32
    ends: torch.Tensor    # [B] int32


@triton.jit
def _ngram_ban_kernel(
    logits_ptr, stride_b, stride_v,
    hist_ptr, hist_stride, count_ptr, size_ptr, window_ptr, exempt_ptr,
    ids_ptr, saved_ptr, ends_ptr, V,
    H: tl.constexpr, NUM_EXEMPT: tl.constexpr, BLOCK: tl.constexpr,
):
    """One row. Its span is its last min(count, H, window or H) tokens; each
    n-gram ending at j inside it whose first n - 1 tokens are the row's last
    n - 1 bans token j. Ids and logits are saved before any is overwritten,
    so a token banned twice is saved as it was. A prompt id past the logits'
    width (a placeholder the head doesn't score) bans nothing."""
    row = tl.program_id(0)
    n = tl.load(size_ptr + row)
    total = tl.load(count_ptr + row)
    window = tl.load(window_ptr + row)
    span = tl.minimum(total, H)
    span = tl.where(window > 0, tl.minimum(span, window), span)
    first = total - span + n - 1
    ends = tl.where(n > 0, tl.maximum(total - first, 0), 0)
    tl.store(ends_ptr + row, ends)
    hist = hist_ptr + row * hist_stride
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
    hist_ptr, hist_stride, count_ptr, sampled_ptr,
    H: tl.constexpr, BLOCK: tl.constexpr,
):
    """One row: its banned logits back, then its drawn token onto its ring."""
    row = tl.program_id(0)
    ends = tl.load(ends_ptr + row)
    logits = logits_ptr + row * stride_b
    lanes = tl.arange(0, BLOCK)
    for start in range(0, ends, BLOCK):
        k = start + lanes
        tok = tl.load(ids_ptr + row * H + k, mask=k < ends, other=-1)
        value = tl.load(saved_ptr + row * H + k, mask=tok >= 0, other=0.0)
        tl.store(logits + tok * stride_v, value.to(logits_ptr.dtype.element_ty), mask=tok >= 0)
    total = tl.load(count_ptr + row)
    tl.store(hist_ptr + row * hist_stride + total % H, tl.load(sampled_ptr + row).to(tl.int32))
    tl.store(count_ptr + row, total + 1)


def ban_ngrams(logits: torch.Tensor, rows: NGramRows) -> NGramBan:
    """Set to -inf, in place, each logit of ``logits [B, V]`` that HF's
    ``NoRepeatNGramLogitsProcessor`` would, over each row's window; hand the
    result to `unban_ngrams` after the draw. Graph-safe."""
    batch = logits.shape[0]
    history = rows.tokens.shape[1]
    ids = torch.empty((batch, history), dtype=torch.int32, device=logits.device)
    saved = torch.empty((batch, history), dtype=torch.float32, device=logits.device)
    ends = torch.empty(batch, dtype=torch.int32, device=logits.device)
    exempt = rows.exempt
    with torch.cuda.device(logits.device):
        _ngram_ban_kernel[(batch,)](
            logits, logits.stride(0), logits.stride(1),
            rows.tokens, rows.tokens.stride(0), rows.count, rows.size, rows.window,
            exempt if exempt is not None else rows.count,  # a placeholder pointer
            ids, saved, ends, logits.shape[1],
            H=history, NUM_EXEMPT=0 if exempt is None else exempt.numel(), BLOCK=_BLOCK, num_warps=4,
        )
    return NGramBan(ids, saved, ends)


def unban_ngrams(logits: torch.Tensor, ban: NGramBan, rows: NGramRows, sampled: torch.Tensor) -> None:
    """Undo ``ban`` on ``logits``, and append each row's ``sampled`` token to
    ``rows`` (every row: the caller keeps the rows whose draw counts). Graph-safe."""
    with torch.cuda.device(logits.device):
        _ngram_unban_kernel[(logits.shape[0],)](
            logits, logits.stride(0), logits.stride(1), ban.ids, ban.saved, ban.ends,
            rows.tokens, rows.tokens.stride(0), rows.count, sampled,
            H=rows.tokens.shape[1], BLOCK=_BLOCK, num_warps=4,
        )
