"""Multi-head latent attention in Triton, for GPUs without FlashInfer's MLA kernels (AMD).

The counterpart of ``FlashInferMLAManager`` over the same ``KVLayout.MLA`` cache, one
``[ckv | kpe]`` latent per token, with the same call: the absorbed ``q_nope``
(``[tokens, heads, kv_lora_rank]``) and the rope query ``q_pe`` in, ``[tokens, heads,
kv_lora_rank]`` out, which the layer takes through ``W_UV``. Each row's queries are the last
positions of its row, causal from there.

One kernel serves prefill and decode. A program takes ``BLOCK_Q`` queries of one row times a
block of heads (at least 16 rows for the dot), finds its row from ``cu_seqlens_q`` and walks the
row's keys in tiles of ``TILE`` tokens through the block table, online-softmax. A tile never
spans two pages, keys past the row's length load as zeros (a recycled page may hold anything
there), and a rope part of 0 columns (a NoPE model) is a compile-time branch. A decode step
(every row the same few queries) also splits each row's keys over ``segments`` programs, whose
partials a second kernel merges. The adaptation of vLLM's and AITER's Triton unified MLA
attention (Apache-2.0), with the value loads masked.

A captured step pins its grid, its segment count and ``max_seqlen_k`` per bucket; the rows and
their query counts within a bucket's tokens are read on device, so any split replays.
"""

import logging
from typing import NamedTuple

import numpy as np
import torch

from mstar.engine.resources.attn.aiter import (
    _image_numel,
    _PlanImage,
    _row_pages,
    _Rows,
    _Staged,
    kernel_rows,
    stage_plan,
)
from mstar.engine.resources.attn.base import AttentionManager, EagerSlotKey
from mstar.engine.resources.attn.config import AttentionStep, refuse_context_only
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.kv.plan import KVPlanOutputs
from mstar.engine.resources.step import SlotLease, StepContext
from mstar.utils.h2d import PinnedStager

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - a CPU install without triton
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

# Rows of up to this many queries each, all alike (decode, an MTP verify block), split their
# keys over segments; others run one program per query block.
MAX_DECODE_QUERIES = 8
# the most tokens a tile holds, and the fewest (tl.dot's smallest operand)
MAX_TILE, MIN_TILE = 32, 16
# query rows a program attends at once: tl.dot's smallest operand
_BLOCK_M = 16
# most heads a program holds
_MAX_BLOCK_H = 16
_MAX_SEGMENTS = 32
_DTYPES = (torch.bfloat16, torch.float16)
# a SINK_PAGE column past each row's pages, never read (a row reads only its own pages, and a
# row with none, length 0, reads nothing): the table keeps a column for a page-less row
_PAD_COLS = 1


def tile_size(page_size: int) -> int | None:
    """Tokens per key tile for a cache of ``page_size``-token pages: the largest power of two
    of at most ``MAX_TILE`` that divides the page, so no tile spans two pages; None where it
    would be under ``MIN_TILE``."""
    tile = MAX_TILE
    while tile >= MIN_TILE:
        if page_size % tile == 0:
            return tile
        tile //= 2
    return None


def _pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def head_blocking(heads: int) -> tuple[int, int, int]:
    """``(block_h, block_q, head_blocks)``: heads a program holds, queries of its row it takes
    with them (so it holds at least ``_BLOCK_M`` rows), and programs a query block spans."""
    block_h = min(_pow2(heads), _MAX_BLOCK_H)
    return block_h, max(1, _BLOCK_M // block_h), -(-heads // block_h)


def check_triton_mla(kv_config: PagedKVConfig, dtype: torch.dtype) -> None:
    """Refuse at build time a cache the kernel can't read."""
    if not _HAS_TRITON:
        raise RuntimeError("attention backend 'triton_mla' needs triton")
    if kv_config.layout != KVLayout.MLA:
        raise ValueError(f"attention backend 'triton_mla' reads a KVLayout.MLA cache, not {kv_config.layout}")
    if dtype not in _DTYPES:
        raise ValueError(f"attention backend 'triton_mla': KV dtype {dtype} is not supported; use bfloat16")
    rank, rope = kv_config.kv_lora_rank, kv_config.qk_rope_head_dim
    if rank < 16 or rank & (rank - 1):
        raise ValueError(f"attention backend 'triton_mla': kv_lora_rank {rank} must be a power of two of at least 16")
    if rope and (rope < 16 or rope & (rope - 1)):
        raise ValueError(
            f"attention backend 'triton_mla': qk_rope_head_dim {rope} must be 0 or a power of two of at least 16")
    if tile_size(kv_config.tokens_per_page) is None:
        raise ValueError(
            f"attention backend 'triton_mla': page_size {kv_config.tokens_per_page} is not a multiple of {MIN_TILE}")
    if not kv_config.qo_heads_given:
        raise ValueError("attention backend 'triton_mla' needs the cache's num_qo_heads, the model's query heads")


if _HAS_TRITON:

    @triton.jit
    def _find_row(cu_q, q_block, num_rows, BLOCK_Q: tl.constexpr):
        """The row whose query blocks hold ``q_block``: row i's start at ``cu_q[i] // BLOCK_Q + i``
        (an upper bound on the blocks before it, so a row's blocks never overlap the next's)."""
        lo: tl.int32 = 0
        hi = num_rows
        while lo < hi:
            mid = (lo + hi) // 2
            if tl.load(cu_q + mid) // BLOCK_Q + mid <= q_block:
                lo = mid + 1
            else:
                hi = mid
        return lo - 1

    # num_rows stays a runtime int at 1 too: _find_row's search narrows it in a loop
    @triton.jit(do_not_specialize=["num_rows"])
    def _mla_attn_kernel(
        qn, qp, kv, block_table, seq_lens, cu_q, out, part, part_ml,
        scale, num_rows: tl.int32,
        s_qn0, s_qn1, s_qp0, s_qp1, s_kv_page, s_kv_tok, s_bt, s_o0, s_o1,
        H: tl.constexpr, L: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, PAGE: tl.constexpr,
        TILE: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_H: tl.constexpr, HEAD_BLOCKS: tl.constexpr,
        SEGMENTS: tl.constexpr,
    ):
        BLOCK_M: tl.constexpr = BLOCK_Q * BLOCK_H
        q_block = tl.program_id(0) // HEAD_BLOCKS
        head_block = tl.program_id(0) % HEAD_BLOCKS
        seg = tl.program_id(1)
        row = _find_row(cu_q, q_block, num_rows, BLOCK_Q)
        q_start = tl.load(cu_q + row)
        q_len = tl.load(cu_q + row + 1) - q_start
        local = q_block - (q_start // BLOCK_Q + row)
        if local * BLOCK_Q < q_len:
            m = tl.arange(0, BLOCK_M)
            q_pos = local * BLOCK_Q + m // BLOCK_H  # the query's index among its row's
            # int64: a strided q (heads major underneath) can put a head past 2**31 elements
            head = (head_block * BLOCK_H + m % BLOCK_H).to(tl.int64)
            live_q = (q_pos < q_len) & (head < H)
            tok = (q_start + q_pos).to(tl.int64)
            d = tl.arange(0, L)
            q_lat = tl.load(qn + tok[:, None] * s_qn0 + head[:, None] * s_qn1 + d[None, :],
                            mask=live_q[:, None], other=0.0)
            r = tl.arange(0, RP)
            if R > 0:
                q_rope = tl.load(qp + tok[:, None] * s_qp0 + head[:, None] * s_qp1 + r[None, :],
                                 mask=live_q[:, None] & (r < R)[None, :], other=0.0)
            seq_len = tl.load(seq_lens + row)
            ctx = seq_len - q_len  # the keys before this step's queries
            # the keys the block's last query sees, in tiles, and this segment's share of them
            # (none for a row with no keys, whose queries come out zero)
            n_tiles = tl.cdiv(tl.maximum(tl.minimum(ctx + (local + 1) * BLOCK_Q, seq_len), 0), TILE)
            per_seg = tl.cdiv(n_tiles, SEGMENTS)
            t_lo = seg * per_seg
            t_hi = tl.minimum(t_lo + per_seg, n_tiles)
            m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
            l_i = tl.zeros([BLOCK_M], tl.float32)
            acc = tl.zeros([BLOCK_M, L], tl.float32)
            qk_scale = scale * 1.4426950408889634  # exp2 in place of exp
            t_off = tl.arange(0, TILE)
            for t in range(t_lo, t_hi):
                pos = t * TILE + t_off
                page = tl.load(block_table + row.to(tl.int64) * s_bt + (t * TILE) // PAGE).to(tl.int64)
                slot = ((t * TILE) % PAGE + t_off).to(tl.int64)
                rows_ptr = kv + page * s_kv_page + slot[:, None] * s_kv_tok
                live_k = pos < seq_len
                # zeros past the row's length: 0 * a stale NaN there would poison the output
                k = tl.load(rows_ptr + d[None, :], mask=live_k[:, None], other=0.0)
                s = tl.dot(q_lat, tl.trans(k))
                if R > 0:
                    k_rope = tl.load(rows_ptr + L + r[None, :], mask=live_k[:, None] & (r < R)[None, :], other=0.0)
                    s += tl.dot(q_rope, tl.trans(k_rope))
                seen = (pos[None, :] <= (ctx + q_pos)[:, None]) & live_k[None, :] & live_q[:, None]
                s = tl.where(seen, s * qk_scale, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_ref = tl.where(m_new > float("-inf"), m_new, 0.0)
                p = tl.math.exp2(s - m_ref[:, None])
                alpha = tl.math.exp2(m_i - m_ref)
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(k.dtype), k)
                m_i = m_new
            if SEGMENTS == 1:
                o = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
                tl.store(out + tok[:, None] * s_o0 + head[:, None] * s_o1 + d[None, :],
                         o.to(out.dtype.element_ty), mask=live_q[:, None])
            else:
                # partials relative to m_i (log2 domain); an empty segment leaves -inf, 0, 0
                p_idx = (tok * H + head) * SEGMENTS + seg
                tl.store(part + p_idx[:, None] * L + d[None, :], acc, mask=live_q[:, None])
                tl.store(part_ml + p_idx * 2, m_i, mask=live_q)
                tl.store(part_ml + p_idx * 2 + 1, l_i, mask=live_q)

    @triton.jit(do_not_specialize=["num_rows"])
    def _mla_merge_kernel(part, part_ml, out, cu_q, num_rows: tl.int32, s_o0, s_o1,
                          H: tl.constexpr, L: tl.constexpr, SEGMENTS: tl.constexpr):
        """One (token, head): the segments' partials merged by their maxima."""
        tok = tl.program_id(0)
        head = tl.program_id(1).to(tl.int64)  # a strided out can put a head past 2**31 elements
        if tok < tl.load(cu_q + num_rows):
            sg = tl.arange(0, SEGMENTS)
            base = (tok.to(tl.int64) * H + head) * SEGMENTS
            m_s = tl.load(part_ml + (base + sg) * 2)
            l_s = tl.load(part_ml + (base + sg) * 2 + 1)
            top = tl.max(m_s, 0)
            top = tl.where(top > float("-inf"), top, 0.0)
            w = tl.math.exp2(m_s - top)
            den = tl.sum(w * l_s, 0)
            d = tl.arange(0, L)
            acc = tl.load(part + (base + sg)[:, None] * L + d[None, :])
            o = tl.sum(acc * w[:, None], 0) / tl.where(den > 0, den, 1.0)
            tl.store(out + tok.to(tl.int64) * s_o0 + head * s_o1 + d, o.to(out.dtype.element_ty))


def segments_for(programs: int, max_tiles: int, cu_count: int) -> int:
    """Segments a decode step splits each row's keys over: enough programs to cover the GPU
    about four times, no more than the longest row has tiles. A power of two."""
    want = -(-4 * cu_count // max(1, programs))
    return max(1, min(_pow2(want), _MAX_SEGMENTS, _pow2(max(1, max_tiles))))


def mla_attention(q_nope, q_pe, kv, block_table, seq_lens, cu_q, out, *, num_rows, scale, page_size,
                  segments=1):
    """``out[:T]`` = MLA of ``q_nope (T, H, L)`` / ``q_pe (T, H, R)`` over ``kv (pages, page_size,
    L + R)``: row i holds queries ``cu_q[i]:cu_q[i+1]``, the last of its ``seq_lens[i]`` keys, whose
    pages are ``block_table[i]``. ``segments`` > 1 splits each row's keys and merges them after.
    T may run past ``cu_q[num_rows]`` (a captured bucket's padding); those rows stay unwritten."""
    T, H, L = q_nope.shape
    R = q_pe.shape[2] if q_pe is not None else 0
    assert kv.shape[-1] == L + R and kv.stride(-1) == 1 and q_nope.stride(-1) == 1
    assert out.shape == (T, H, L) and out.stride(-1) == 1
    if num_rows == 0 or T == 0:
        return out  # no row for a program to find
    tile = tile_size(page_size)
    block_h, block_q, head_blocks = head_blocking(H)
    grid = ((T // block_q + num_rows) * head_blocks, segments)
    qp = q_pe if R else q_nope
    part = part_ml = out
    if segments > 1:
        part = torch.empty(T * H * segments * L, dtype=torch.float32, device=out.device)
        part_ml = torch.empty(T * H * segments * 2, dtype=torch.float32, device=out.device)
    _mla_attn_kernel[grid](
        q_nope, qp, kv, block_table, seq_lens, cu_q, out, part, part_ml,
        float(scale), num_rows,
        q_nope.stride(0), q_nope.stride(1), qp.stride(0), qp.stride(1), kv.stride(0), kv.stride(1),
        block_table.stride(0), out.stride(0), out.stride(1),
        H=H, L=L, R=R, RP=max(16, R), PAGE=page_size, TILE=tile, BLOCK_Q=block_q, BLOCK_H=block_h,
        HEAD_BLOCKS=head_blocks, SEGMENTS=segments, num_warps=4, num_stages=1,
    )
    if segments > 1:
        _mla_merge_kernel[(T, H)](part, part_ml, out, cu_q, num_rows, out.stride(0), out.stride(1),
                                  H=H, L=L, SEGMENTS=segments, num_warps=4)
    return out


def uniform_rows(qo_indptr: np.ndarray) -> bool:
    """Whether every row of a plan has the same number of query tokens (at least one)."""
    spans = np.diff(qo_indptr)
    return spans.size > 0 and int(spans.min()) == int(spans.max()) > 0


def _cu_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 1
    return torch.cuda.get_device_properties(device).multi_processor_count


class _MLAPlan(NamedTuple):
    staged: _Staged
    # programs a row's keys split over: > 1 on decode steps
    segments: int


class TritonMLAManager(AttentionManager):
    """Absorbed MLA on ``mla_attention`` (see the module docstring).

    A captured step stages into static buffers per (bucket, slot, label): a block table as wide
    as a row of the bucket can be and ``max_seqlen_k`` pinned to the cache's ``max_seq_len``,
    with the segment count fixed by the bucket (a decode bucket, the same few queries a row,
    splits; a packed bucket doesn't). An eager step stages into per-(label, slot) buffers sized
    to the step.
    """

    supports_drop = True

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: PagedKVConfig,
        sm_scale: float | None = None,
    ):
        if sm_scale is None:
            raise ValueError(
                "AttentionConfig.sm_scale must be set for MLA: the kernel scores the absorbed "
                "latent, so it needs the original qk head dim's scale"
            )
        check_triton_mla(kv_config, dtype)
        self._kv_cache_name = kv_cache
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._scale = float(sm_scale)
        self._rank = kv_config.kv_lora_rank
        self._rope = kv_config.qk_rope_head_dim
        self._heads = kv_config.num_qo_heads
        self._tile = tile_size(kv_config.tokens_per_page)
        self._cus = _cu_count(torch.device(device))

        self._cg_images: dict[CGSlotKey, _PlanImage] = {}
        self._eager_images: dict[EagerSlotKey, _PlanImage] = {}
        self._stager = PinnedStager(torch.int32)
        # the (rows, segments) each captured key was first planned with
        self._cg_kinds: dict[CGSlotKey, tuple] = {}
        self._current_plans: dict[str, _MLAPlan] = {}
        self._preplan_plans: dict[str, _MLAPlan] = {}
        self._preplanned = False

    @property
    def uses_kernel(self) -> bool:
        return True

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        # plan copies into device buffers that a replay reads
        return True

    def _segments(self, rows: int, tokens: int, max_seqlen_k: int) -> int:
        """A decode step's segments for ``rows`` rows of ``tokens`` queries in all."""
        block_h, block_q, head_blocks = head_blocking(self._heads)
        programs = (tokens // block_q + rows) * head_blocks
        return segments_for(programs, -(-max_seqlen_k // self._tile), self._cus)

    def plan(self, step: AttentionStep, ctx: StepContext):
        refuse_context_only(step, type(self).__name__)
        self.reset_default_cursors()
        lease = ctx.slot_lease
        assert not ctx.is_preplan or lease is not None, "preplan requires a cuda graph step"
        assert not (self._preplanned and ctx.is_preplan), "MLA preplan already pending"
        if self._preplanned:
            self._current_plans = self._preplan_plans
            self._preplan_plans = {}
            self._preplanned = False
            return
        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, f"Triton MLA expected plan result from {self._kv_cache_name}"
        page_size = self._kv_config.tokens_per_page
        plans = {}
        for label, kv_out in plan_outputs.items():
            rows = kernel_rows(kv_out.cpu_indptrs, page_size)
            # a row with no pages has no keys: its queries come out zero, as FlashInfer's MLA
            # gives them, rather than reading the sink page's first latent
            rows = rows._replace(kv_lens=np.where(np.diff(rows.kv_indptr) > 0, rows.kv_lens, 0).astype(np.int32))
            if not step.causal and int(np.diff(rows.qo_indptr).max(initial=1)) > 1:
                # one query per row sees its whole row under the causal mask too
                raise ValueError(
                    "attention backend 'triton_mla' is causal; a non-causal step with more than one "
                    "query per row has no kernel here"
                )
            if lease is not None:
                plans[label] = self._stage_captured(label, rows, lease, ctx.force_prefill)
            else:
                plans[label] = self._stage_eager(label, rows, ctx.slot)
        if ctx.is_preplan:
            self._preplan_plans = plans
            self._preplanned = True
        else:
            self._current_plans = plans

    def _stage_captured(self, label: str, rows: _Rows, lease: SlotLease, force_prefill: bool) -> _MLAPlan:
        num_rows = rows.qo_indptr.shape[0] - 1
        num_tokens = lease.bucket.num_tokens
        # A decode bucket holds the same few queries in every row (one, or an MTP block); a packed
        # bucket's rows vary and hold more. Decided by the bucket alone, so every replay of it
        # runs the grid and segments its capture recorded; the rows themselves are read on device.
        decode = (not force_prefill and num_rows > 0 and num_tokens % num_rows == 0
                  and num_tokens // num_rows <= MAX_DECODE_QUERIES)
        max_k = self._kv_config.max_seq_len
        segments = self._segments(num_rows, num_tokens, max_k) if decode else 1
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        kind = (num_rows, segments)
        first = self._cg_kinds.setdefault(key, kind)
        if first != kind:
            raise RuntimeError(
                f"Triton MLA: bucket {lease.bucket} label {label!r} was captured as (rows, segments) "
                f"{first} and is now planned as {kind}; the graph would replay the wrong grid"
            )
        width = _row_pages(self._kv_config, num_tokens) + _PAD_COLS
        image = self._cg_image(key, _image_numel(num_rows, width))
        max_q = num_tokens // num_rows if decode else num_tokens
        return _MLAPlan(stage_plan(image, rows, width, _PAD_COLS, max_q, max_k), segments)

    def _stage_eager(self, label: str, rows: _Rows, slot: int) -> _MLAPlan:
        num_rows = rows.qo_indptr.shape[0] - 1
        counts = np.diff(rows.kv_indptr)
        width = (int(counts.max()) if num_rows else 0) + _PAD_COLS
        image = self._eager_image(label, slot, _image_numel(num_rows, width))
        max_q = int(np.diff(rows.qo_indptr).max()) if num_rows else 1
        max_k = int(rows.kv_lens.max()) if num_rows else 1
        decode = uniform_rows(rows.qo_indptr) and max_q <= MAX_DECODE_QUERIES
        tokens = int(rows.qo_indptr[-1])
        segments = self._segments(num_rows, tokens, max_k) if decode else 1
        return _MLAPlan(stage_plan(image, rows, width, _PAD_COLS, max_q, max_k), segments)

    def _eager_image(self, label: str, slot: int, numel: int) -> _PlanImage:
        key = EagerSlotKey(label=label, slot=slot)
        image = self._eager_images.get(key)
        if image is None or image.numel < numel:
            image = self._eager_images[key] = _PlanImage(max(numel, 4096), self._device, self._stager)
        return image

    def _cg_image(self, key: CGSlotKey, numel: int) -> _PlanImage:
        image = self._cg_images.get(key)
        if image is None:
            image = self._cg_images[key] = _PlanImage(numel, self._device, self._stager)
        elif image.numel != numel:
            raise RuntimeError(
                f"Triton MLA: bucket {key.bucket} label {key.label!r} now plans a different number "
                "of kernel rows than it was captured with"
            )
        return image

    def clear_preplan(self):
        self._preplanned = False
        self._preplan_plans = {}

    @torch.compiler.disable
    def qo_indptr_buf(self, label: str = "main") -> torch.Tensor | None:
        plan = self._current_plans.get(label)
        return None if plan is None else plan.staged.cu_seqlens_q

    @torch.compiler.disable
    def kv_len_buf(self, label: str = "main") -> torch.Tensor:
        """The rows' planned KV lengths (this step's tokens included), int32 on device."""
        return self._current_plans[label].staged.seqused_k

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
        k: torch.Tensor | None = None, v: torch.Tensor | None = None,
        layer_idx: int | None = None, q_pe: torch.Tensor | None = None,
        return_lse: bool = False,
    ):
        """``q`` is the absorbed ``q_nope`` (``[T, H, kv_lora_rank]``), ``q_pe`` the rope-part
        query (``[T, H, qk_rope_head_dim]``); out ``[T, H, kv_lora_rank]``."""
        del k, v, layer_idx
        if return_lse:
            raise NotImplementedError("attention backend 'triton_mla' returns no log-sum-exp")
        if label is None:
            label = self._default_label
        assert q_pe is not None, "MLA needs the rope-part query"
        return self._attend(q, q_pe, label, kv_cache_layer)

    @torch.compiler.disable
    def _attend(self, q_nope, q_pe, label, kv_cache_layer):
        plan, segments = self._current_plans[label]
        # a q shorter than the plan is read past its end, which shows up later as an async fault
        assert q_nope.shape[0] >= plan.num_tokens, (
            f"Triton MLA: q has {q_nope.shape[0]} tokens, the plan covers {plan.num_tokens}")
        qn = q_nope if q_nope.dtype == self._dtype else q_nope.to(self._dtype)
        qp = q_pe if q_pe.dtype == self._dtype else q_pe.to(self._dtype)
        qn = qn if qn.stride(-1) == 1 else qn.contiguous()
        qp = qp if qp.stride(-1) == 1 else qp.contiguous()
        out = torch.empty(qn.shape[0], qn.shape[1], self._rank, dtype=self._dtype, device=qn.device)
        mla_attention(
            qn, qp if self._rope else None, kv_cache_layer, plan.block_table, plan.seqused_k,
            plan.cu_seqlens_q, out, num_rows=plan.block_table.shape[0], scale=self._scale,
            page_size=self._kv_config.tokens_per_page, segments=segments,
        )
        return out if out.dtype == q_nope.dtype else out.to(q_nope.dtype)
