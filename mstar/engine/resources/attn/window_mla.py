"""Sliding-window MLA over a paged latent cache: each query attends the last ``window`` entries of its row, its own
included.

A window's edges fall anywhere in a page, which FlashInfer's MLA kernel, one page list a row, can't cut. So the kernel
runs as it does for DSA's picks (``dsa/sparse_mla.py``): one row per query over one-token pages, the slots of that
query's window. The slots are the same for every layer of a step, so ``plan`` lays them out once, in pinned memory, and
copies them with the plan, and a layer's call is the kernel alone. FlashInfer's own plan depends on the rows' lengths
only, so a captured step with the lengths of the one before copies its slots and nothing else
(``sparse_mla.SparseGraphPlan``). An eager step whose rows all fit in the window runs the dense plan, the same
computation. On Blackwell TRT-LLM's kernel runs the windows, as the rows of a matrix (``dsa/trtllm_mla.py``).

The pool gives back the pages a window has passed (``LabelLayout.retention``), whole pages off a row's front. A row's
entries are counted from the first one it still holds, as the KV plan's page list is, and it always holds the window of
its next query, so a window's slots come out the same before and after a release.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

import numpy as np
import torch

from mstar.engine.resources.attn.base import EagerSlotKey
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager, FlashInferMLAWrapper
from mstar.engine.resources.base import CGSlotKey, CGSlotSpec
from mstar.engine.resources.dsa import sparse_mla, trtllm_mla
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.step import SlotLease, StepContext
from mstar.utils.h2d import PinnedStager

if TYPE_CHECKING:
    from mstar.distributed.communication import JointGroups
    from mstar.engine.resources.resident import CapturedResidentStep


def window_slots(
    qo_indptr: np.ndarray, kv_indptr: np.ndarray, pages: np.ndarray, kv_lens: np.ndarray, page_size: int, window: int,
    rows: int | None = None, out: np.ndarray | None = None, packed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """``(lens, slots)`` of a step's query rows: ``lens`` the entries each attends, and ``slots``, int32, their cache
    slots (``page * page_size + offset``) row after row, oldest first. Request i's queries are the last of its
    ``kv_lens[i]`` entries, on ``pages[kv_indptr[i]:kv_indptr[i + 1]]``. ``rows`` pads to a captured bucket's rows,
    each reading the plan's first slot. ``slots`` is written into the front of ``out``, int32 with room for a window a
    row, or into an array of its own. Not ``packed``, every row takes ``window`` places, -1 past its slots."""
    queries = np.diff(qo_indptr)
    short = np.flatnonzero(queries > kv_lens)
    if len(short):
        i = int(short[0])
        raise ValueError(f"row {i} queries {queries[i]} entries and holds {kv_lens[i]}: a window attends causally, "
                         "over entries that end at the step's own")
    n = int(qo_indptr[-1])
    if rows is None:
        rows = n
    elif n > rows:
        raise ValueError(f"{n} query rows on a bucket of {rows}")
    if out is None:
        out = np.empty(rows * window, dtype=np.int32)
    # per query: the entries its request holds up to it, and where the request starts among all the held entries
    if len(queries) == n and (queries == 1).all():
        held, start = kv_lens, kv_indptr[:-1] * page_size
    else:
        held = np.repeat(kv_lens - qo_indptr[1:], queries) + np.arange(1, n + 1)
        start = np.repeat(kv_indptr[:-1] * page_size, queries)
    # every held entry's slot, page after page, behind room for the first ones' windows: ``ending[e]`` is the window
    # that ends at entry e
    entries = len(pages) * page_size
    slot = np.zeros(window - 1 + entries, dtype=np.int32)
    np.add(pages[:, None] * page_size, np.arange(page_size, dtype=np.int32),
           out=slot[window - 1:].reshape(len(pages), page_size))
    ending = np.ndarray((entries, window), np.int32, slot, strides=(slot.itemsize, slot.itemsize))
    wide = out[:rows * window].reshape(rows, window)
    last = start + held - 1
    for r in range(0, n, 512):  # numpy gathers into an array of its own: blocks of rows keep that in cache
        wide[r:min(r + 512, n)] = ending[last[r:r + 512]]
    wide[n:] = ending[:1]
    lens = np.ones(rows, dtype=np.int64)
    np.minimum(held, window, out=lens[:n])
    partial = np.flatnonzero(lens < window)
    if not len(partial):
        return lens, wide.reshape(-1)
    if not packed:
        # a query short of the window has its entries last in its row
        at = np.arange(window) + window - lens[partial, None]
        wide[partial] = np.where(at < window, np.take_along_axis(wide[partial], np.minimum(at, window - 1), 1), -1)
        return lens, wide.reshape(-1)
    # a query short of the window has its entries last in its row; the rows before the first such one lie packed
    row = int(partial[0])
    rest = wide[row:][np.arange(window) >= window - lens[row:, None]]
    total = row * window + len(rest)
    out[row * window:total] = rest
    return lens, out[:total]


class WindowPlan:
    """One label's windowed attention for a step, with ``FlashInferMLAWrapper``'s calls: ``plan`` on the KV plan's
    index arrays, then ``run`` per layer. ``captured`` is a bucket's sparse plan, whose rows and requests a graph
    fixed. Without it, ``eager`` makes each step's plan, or ``dense`` runs a step whose rows fit in the window; off
    the kernel (``eager`` None) the torch reference runs."""

    def __init__(
        self, owner: "WindowedMLAManager", dense: FlashInferMLAWrapper | None = None,
        eager: sparse_mla.EagerSparsePlans | trtllm_mla.TrtllmEagerPlans | None = None,
        captured: sparse_mla.SparseGraphPlan | trtllm_mla.TrtllmGraphPlan | None = None, requests: int | None = None,
    ):
        self._owner, self._dense, self._eager, self._captured = owner, dense, eager, captured
        # the requests' query offsets, then their lengths: what `qo_indptr_buf` and `kv_len_buf` give
        self._requests = requests
        self._offsets = None if captured is None else torch.zeros(
            2 * requests + 1, dtype=torch.int32, device=owner.device)
        # this step's: whether the dense plan runs it, its query rows, and its sparse plan or the reference's slots
        self._runs_dense = False
        self._rows = 0
        self._sparse: (
            sparse_mla.SparseGraphPlan | sparse_mla.EagerSparsePlan | trtllm_mla.TrtllmPlan | None) = captured
        self._reference: tuple[torch.Tensor, list[int]] | None = None

    @property
    def _qo_indptr_buf(self) -> torch.Tensor:
        return self._offsets[:self._requests + 1]

    @property
    def _kv_len_buf(self) -> torch.Tensor:
        return self._offsets[self._requests + 1:]

    def plan(
        self, qo_indptr: torch.Tensor, paged_kv_indptr: torch.Tensor, paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor, causal: bool = True, dtype: torch.dtype = torch.bfloat16, **kwargs,
    ) -> None:
        if not causal:
            raise ValueError("a sliding window attends causally, and the step's queries don't")
        owner, page = self._owner, self._owner.page_size
        qo, indptr = qo_indptr.numpy().astype(np.int64), paged_kv_indptr.numpy().astype(np.int64)
        held = np.diff(indptr)
        kv_lens = np.where(held > 0, (held - 1) * page + paged_kv_last_page_len.numpy(), 0)
        if self._captured is None:
            self._requests = len(kv_lens)
            self._offsets = torch.empty(2 * self._requests + 1, dtype=torch.int32, device=owner.device)
        elif len(kv_lens) != self._requests:
            raise ValueError(f"a plan of {len(kv_lens)} requests on a bucket of {self._requests}")
        owner.stage(self._offsets, np.concatenate([qo, kv_lens]))
        self._rows = int(qo[-1])
        self._runs_dense = self._captured is None and self._dense is not None and kv_lens.max() <= owner.window
        if self._runs_dense:
            self._dense.plan(qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, causal=True,
                             dtype=dtype, **kwargs)
            return
        if self._captured is not None:
            self._rows = self._captured.rows
        plans = self._captured or self._eager
        with owner.slot_buffer(self._rows) as buffer:
            lens, slots = window_slots(
                qo, indptr, paged_kv_indices.numpy(), kv_lens, page, owner.window, self._rows, buffer,
                packed=plans is None or plans.packs)
            if self._captured is not None:
                self._captured.plan(lens.tolist(), *owner.geometry, packed=slots)
            elif self._eager is not None:
                self._sparse = self._eager.plan(lens.tolist(), owner.window, *owner.geometry, packed=slots)
            else:
                wide = np.full((len(lens), owner.window), -1, dtype=np.int32)
                wide[np.arange(owner.window) < lens[:, None]] = slots
                self._reference = torch.from_numpy(wide).to(owner.device), lens.tolist()

    def gather(self, lens: torch.Tensor, slots: torch.Tensor) -> None:
        """A captured plan's rows from the device, in a resident step's graph: what ``plan`` copies in from the host."""
        self._captured.gather(lens, slots)

    @torch.compiler.disable
    def run(self, q_nope: torch.Tensor, q_pe: torch.Tensor, kv_cache_layer: torch.Tensor, return_lse: bool = False):
        """As ``FlashInferMLAWrapper.run``: ``[T, H, kv_lora_rank]``, and with ``return_lse`` the natural log-sum-exp
        of the window's scores ``[T, H]`` fp32."""
        if self._runs_dense:
            return self._dense.run(q_nope, q_pe, kv_cache_layer, return_lse=return_lse)
        if q_nope.shape[0] != self._rows:
            # the kernel would read query rows past the tensor's end
            raise ValueError(f"{q_nope.shape[0]} query rows on a windowed plan of {self._rows}")
        if self._sparse is None:
            slots, lens = self._reference
            return sparse_mla.reference(q_nope, q_pe, kv_cache_layer, slots, lens, self._owner.geometry[-1], return_lse)
        return self._sparse.attend(q_nope, q_pe, kv_cache_layer, return_lse=return_lse)


class WindowedMLAManager(FlashInferMLAManager):
    """``FlashInferMLAManager`` for a read through ``Window(sliding_window)``."""

    def __init__(self, *args, sliding_window: int, group: "JointGroups | None" = None, **kwargs):
        """``group``: the node's ranks, which all attend on one kernel."""
        super().__init__(*args, **kwargs)
        cfg = self._kv_config
        self.window, self.device, self.page_size = sliding_window, self._device, cfg.tokens_per_page
        # what a sparse plan is planned at, as `sparse_mla` takes it
        self.geometry = (cfg.num_qo_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim, self._wrapper_kwargs["sm_scale"])
        if self.uses_kernel and self._dtype != torch.bfloat16:
            raise ValueError(f"a windowed MLA read plans bf16 latents, and KV {self._kv_cache_name!r} is {self._dtype}")
        # a segment holds many decode steps' slots, or one large prefill's; at most two steps are in flight
        self._stager = PinnedStager(torch.int32, numel=1024 * self.window, depth=3)
        self._trtllm = trtllm_mla.usable(cfg, self.device, self.window, self._kv_cache_name, group)
        # the rows' lengths for it: the stager above is lent out while a plan is made
        self._lens_stager = PinnedStager(torch.int32)
        self._eager_sparse = None
        if self.uses_kernel:
            self._eager_sparse = (
                trtllm_mla.TrtllmEagerPlans(self._workspace, self._lens_stager, heads=cfg.num_qo_heads)
                if self._trtllm
                else sparse_mla.EagerSparsePlans(self._workspace)
            )
        self._window_plans: dict[CGSlotKey | EagerSlotKey, WindowPlan] = {}
        # capture slot -> the slot list its buckets' plans share, which each step's plan fills
        self._slot_indices: dict[int, torch.Tensor] = {}

    def fingerprint(self) -> bytes:
        # the window shapes every later layer's entries
        return fingerprint(type(self).__name__, self.window)

    def stage(self, dst: torch.Tensor, values: np.ndarray) -> None:
        """``values`` into the int32 ``dst`` in one copy from pinned memory, on the current stream."""
        self._stager.copy_(dst, values.astype(np.int32, copy=False))

    def slot_buffer(self, rows: int) -> AbstractContextManager[np.ndarray]:
        """Pinned room for ``rows`` windows of slots, to fill and plan from inside the ``with``. It grows to the largest
        step planned, which a bucket's capture plans before any request."""
        return self._stager.lend(rows * self.window, self.device)

    def build_accelerator_graph_buffers(self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int) -> None:
        # one sparse plan holds a captured step's rows, up to the rows FlashInfer takes in one
        rows = max((spec.num_tokens for spec in slots), default=0)
        if rows > sparse_mla.MAX_ROWS:
            raise ValueError(f"attention over {self._kv_cache_name!r}: captured buckets of {rows} tokens pass the "
                             f"{sparse_mla.MAX_ROWS} rows of one windowed plan; cap the node's prefill ladder there")
        for slot in {spec.slot for spec in slots}:
            held = self._slot_indices.get(slot)
            # a bucket already built keeps the list it was built on
            if held is None or held.numel() < rows * self.window + 1:
                self._slot_indices[slot] = torch.zeros(
                    rows * self.window + 1, dtype=torch.int32, device=self._device)

    def _cg_wrapper(self, lease: SlotLease, label: str, num_rows: int) -> WindowPlan:
        if not self.uses_kernel:
            return super()._cg_wrapper(lease, label, num_rows)  # refuses
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        plan = self._window_plans.get(key)
        if plan is None:
            rows, indices = lease.bucket.num_tokens, self._slot_indices.get(lease.slot)
            if indices is not None and indices.numel() < rows * self.window + 1:
                indices = None  # the plan makes its own
            workspace = self._workspace
            if self._trtllm:
                heads, _, _, sm_scale = self.geometry
                if indices is None:
                    indices = torch.zeros(rows * self.window, dtype=torch.int32, device=self.device)
                captured = trtllm_mla.TrtllmGraphPlan(
                    rows, self.window, heads, sm_scale, workspace, self._lens_stager, indices)
            else:
                captured = sparse_mla.SparseGraphPlan(rows, self.window, workspace, indices)
            plan = self._window_plans[key] = WindowPlan(self, requests=num_rows, captured=captured)
        return plan

    # Resident planning: TRT-LLM's kernel takes the windows as a matrix of slots, which the graph can lay out from the
    # rows' lengths and pages on the device.
    resident_runs = True

    def resident_refusal(self) -> str | None:
        return None if self._trtllm else "FlashInfer's sparse MLA plans each step's windows on the host"

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        super().resident_gather(step)
        pool = self._kv_cache_name
        stream, (group,) = step.streams[pool], step.group_tables[pool]
        key = CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label)
        plan, span = self._window_plans[key], stream.span
        # each query's position, and the window that ends there: ``held`` entries, oldest first
        at = step.buffers.kv_len[pool][:, None] + torch.arange(span, device=self.device)
        at, slots = at.view(-1, 1), step.slots.repeat_interleave(span)[:, None]
        held = torch.clamp(at + 1, max=self.window)
        t = torch.arange(self.window, device=self.device)
        entry = torch.clamp(at + 1 - held + t, max=at)
        page = torch.div(entry, group.page_size, rounding_mode="floor")
        col = page % group.ring if group.ring else page
        pages = step.store[slots * group.table.stride + group.table.col + col]
        plan.gather(held.view(-1), torch.where(t < held, pages * group.page_size + entry % group.page_size, -1))
        step.reads_tables = True

    def _eager_wrapper(self, label: str, slot: int) -> WindowPlan:
        key = EagerSlotKey(label=label, slot=slot)
        plan = self._window_plans.get(key)
        if plan is None:
            plan = self._window_plans[key] = WindowPlan(
                self, dense=super()._eager_wrapper(label, slot), eager=self._eager_sparse)
        return plan

    def plan(self, step: AttentionStep, ctx: StepContext):
        if step.context_only:
            raise ValueError(f"attention over {self._kv_cache_name!r}: a context_only step's queries aren't its row's "
                             "own entries, which a sliding window ends at")
        return super().plan(step, ctx)
