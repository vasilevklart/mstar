"""FlashInfer utility wrappers for batched paged attention.

Provides:
- FlashInferPrefillWrapper: batched prefill with paged KV cache, optional CUDA graph mode
- FlashInferDecodeWrapper: batched decode with paged KV cache, optional CUDA graph mode

CUDA graph mode requires:
- Static buffer pointers passed at construction (qo_indptr_buf, paged_kv_indptr_buf, etc.)
- plan() updates values via .copy_() without reallocating
- The same wrapper object must be used during both capture and replay

Adapted from VoxServe's flashinfer_utils.py for our KV cache layout:
  [num_layers, max_pages, 2, page_size, num_kv_heads, head_dim]
(VoxServe uses [n_pages, 2, page_size, n_heads, head_dim] without layer dim.)
"""

import dataclasses
import functools
import logging
import math
from abc import ABC, abstractmethod

import numpy as np
import torch
import triton
import triton.language as tl

from mstar.engine.resources.attn.workspace import Workspace
from mstar.platforms import current_platform

logger = logging.getLogger(__name__)

# A captured wrapper's later plans call FlashInfer's planner module directly
# (``_plan_direct``): most of FlashInfer's ``plan()`` is Python that gives the
# same answer every step of a captured bucket. vLLM and SGLang do the same
# (vLLM's fast_plan_decode over FlashInfer's fast_decode_plan, SGLang's
# fast_prefill_plan) with FlashInfer pinned to one version, because the
# direct call restates FlashInfer's planner arguments and per-plan state.
# So it runs only on the one build checked for each platform here; on any
# other, a captured wrapper plans with ``plan()``. NVIDIA's is the release
# pyproject.toml pins. ROCm's is AMD's build the install docs name: its
# prefill and decode planners take 0.7.2's arguments (the prefill module's,
# which tensor-core decode also plans with, through
# ``_plan_with_upstream_signature``), and its plan keeps the row count as a
# view of the qo_indptr it was given (``_pin_row_count``). Each entry also
# records what else was checked on that build. Before changing one, run on
# that platform's GPU test_flashinfer_direct_plan.py, which compares the
# direct path with ``plan()``, and the captured mixed step's replans:
# test_attn_mixed_split.py on NVIDIA, test/rocm/test_attn_mixed_split_rocm.py
# on ROCm.


@dataclasses.dataclass(frozen=True)
class CheckedFlashInfer:
    """A FlashInfer build the direct planner calls were checked against, and
    what else was checked on it."""

    version: str
    # its plan keeps the step's row count (``_qo_indptr_last``), which the
    # direct prefill path then restates
    keeps_qo_indptr_last: bool
    # a resident step may fill a direct-planned decode wrapper's paged arrays
    # in its graph and replay repeats off them (``supports_gather_resident``)
    resident: bool


DIRECT_PLAN_FLASHINFER_VERSIONS = {
    "cuda": CheckedFlashInfer("0.7.2", keeps_qo_indptr_last=True, resident=True),
    # resident steps are unchecked on it
    "rocm": CheckedFlashInfer("0.6.18+amd.2", keeps_qo_indptr_last=False, resident=False),
}


@functools.cache
def _checked_flashinfer() -> CheckedFlashInfer | None:
    """The installed FlashInfer's entry in ``DIRECT_PLAN_FLASHINFER_VERSIONS``,
    or None (with a warning) when it is not the build checked for this
    platform."""
    import flashinfer

    rocm = current_platform.is_rocm()
    checked = DIRECT_PLAN_FLASHINFER_VERSIONS["rocm" if rocm else "cuda"]
    # a stand-in module (CPU tests) has no version: not a checked one
    version = getattr(flashinfer, "__version__", None)
    if version == checked.version:
        return checked
    logger.warning(
        "FlashInfer %s is not the version the attention wrappers' direct planner calls were "
        "checked against (%s), so captured wrappers plan with FlashInfer's plan(), which is "
        "slower. Install %s to use them.",
        version, checked.version,
        f"AMD's FlashInfer v{checked.version} (installation docs)" if rocm
        else f"the pinned version (pip install flashinfer-python=={checked.version})",
    )
    return None


# The head dims FlashInfer instantiates its paged prefill/decode kernels (and
# the split-KV merge, DISPATCH_HEAD_DIM) for. Other sizes raise inside
# FlashInfer (32, 48), crash with an illegal memory access (80, 96, 112) or --
# worst -- run and return wrong values: head_dim 72 gives max |diff| 2.25
# against a torch reference where 128 gives 0.004 (FlashInfer 0.6.18, H100,
# 2026-09-20; 192 computes exactly but has no merge kernel). Refuse them up front.
FLASHINFER_HEAD_DIMS = frozenset({64, 128, 256})


def check_flashinfer_head_dim(head_dim: int, device: torch.device | None = None) -> None:
    """Raise unless FlashInfer's paged attention computes ``head_dim`` exactly.
    Only CUDA runs FlashInfer, so a non-CUDA ``device`` (CPU tests driving the
    wrappers with a stand-in module and toy head dims) is not checked."""
    if device is not None and device.type != "cuda":
        return
    if head_dim not in FLASHINFER_HEAD_DIMS:
        raise ValueError(
            f"FlashInfer paged attention: head_dim {head_dim} is not one of "
            f"{sorted(FLASHINFER_HEAD_DIMS)}. FlashInfer builds its paged prefill/decode and "
            "split-KV merge kernels for these sizes only; other head dims fail inside FlashInfer "
            "or run and return wrong values (72 does). Zero-pad the model's q/k/v to the next "
            "supported size (exact: the padded dims add nothing to the scores, the padded output "
            "dims are zeros to drop) and declare that size as the KV cache's head_dim."
        )


def _prefill_plan_is_direct(w) -> bool:
    """Whether FlashInfer prefill wrapper ``w``'s plan resolved to the one
    path ``_plan_direct`` reproduces, on a checked FlashInfer version: fa2 or
    fa3 under a graph, no custom mask, prefix items, window, soft cap or
    position encoding, a 16-bit KV."""
    return (
        _checked_flashinfer() is not None
        and w._backend in ("fa2", "fa3") and w.is_cuda_graph_enabled and w._jit_module is None
        and w._cached_module is not None and w._custom_mask_buf is None
        and w._prefix_len_ptr is None and w._window_left == -1
        and w._logits_soft_cap == 0.0 and w._pos_encoding_mode == "NONE"
        and w._cached_kv_data_type in (torch.bfloat16, torch.float16)
        and w._max_total_num_rows is not None
    )


# The two FlashInfer decode planners ``_plan_direct`` reproduces: the batch
# prefill module's (tensor-core decode) and the batch decode module's (CUDA-core
# decode, which an MHA model such as Whisper takes: the tensor-core kernel pads
# one query head per KV head to a tile).
_TENSOR_CORE_DECODE, _CUDA_CORE_DECODE = "tensor_cores", "cuda_cores"


def _decode_direct_variant(w) -> str | None:
    """Which planner FlashInfer decode wrapper ``w``'s plan resolved to, when
    ``_plan_direct`` reproduces it on a checked FlashInfer version: fa2
    tensor-core or generic CUDA-core decode, under a graph, one query token per
    row, no window, no soft cap. None otherwise. CUDA-core decode takes the
    generic module under "auto" (unless it resolved to cuDNN) and "fa2" alike."""
    if not (
        _checked_flashinfer() is not None and w.is_cuda_graph_enabled
        and not getattr(w, "_uses_cudnn", False) and w._jit_module is None
        and getattr(w, "_q_len_per_req", 1) in (None, 1) and w._window_left == -1
    ):
        return None
    if w.use_tensor_cores:
        return _TENSOR_CORE_DECODE if w._backend == "fa2" else None
    if w._backend in ("auto", "fa2") and not w._logits_soft_cap:
        return _CUDA_CORE_DECODE
    return None


class PagedKernel(ABC):
    """A paged attention kernel as attention over a context-parallel pool plans and runs it
    (``PlacedAttention.paged_kernel``): over this rank's slots of the pool, or over pages of one
    slot (``context_parallel.OneSlotPages``)."""

    # the plan's query layout on the device, where a kernel keeps one (``select_last_hidden``)
    _qo_indptr_buf: torch.Tensor | None = None

    @abstractmethod
    def plan(
        self, *, paged_kv_indptr: torch.Tensor, paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor, dtype: torch.dtype, **indptrs,
    ) -> None:
        """Plans the rows a ``PagedIndptrs`` lays out (``to_kwargs_dict``: ``qo_indptr`` and
        ``kv_lens`` too, which a decode kernel, one query a row, takes and ignores) and
        ``causal``."""

    @abstractmethod
    def run(
        self, q: torch.Tensor, kv_cache_layer: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        return_lse: bool = False,
    ):
        """The planned attention of ``q`` ``[N, H, D]`` over the paged layer ``kv_cache_layer``, one
        tensor or its ``(k, v)``. Returns ``out``, and with ``return_lse`` also the natural-log lse
        ``[N, H]`` fp32."""


class _DirectPlan:
    """A captured wrapper's direct planner (``_plan_direct``): the arguments
    FlashInfer's planner took in the wrapper's last full plan, fixed but for
    the per-step ones at ``slots``, and the ``key`` that plan was for. A full
    plan rewrites the wrapper state they restate (``run`` reads the causal
    flag and the window), so every full plan drops them first and only one
    that succeeded arms them again (``_FlashInferPaged._plan_full``)."""

    def __init__(self) -> None:
        self.drop()

    def drop(self) -> None:
        self.args: list | None = None
        self.key = None
        self.slots: tuple[int | None, ...] = ()

    def arm(self, key, planner: tuple[list, tuple[int | None, ...]] | None) -> None:
        """After a full plan for ``key`` succeeded: its planner arguments and
        slots, or None where it resolved to a path the direct one doesn't
        reproduce."""
        if planner is not None:
            (self.args, self.slots), self.key = planner, key

    def serves(self, key) -> bool:
        return self.args is not None and self.key == key

    def plan(self, w, *step: torch.Tensor) -> None:
        """FlashInfer wrapper ``w``'s planner, this step's ``step`` at
        ``slots`` (a None slot: one the planner doesn't take)."""
        for at, value in zip(self.slots, step, strict=True):
            if at is not None:
                self.args[at] = value
        w._plan_info = w._cached_module.plan(*self.args)


class _FlashInferPaged(PagedKernel):
    """A FlashInfer paged wrapper whose captured plans can repeat its last
    full plan by calling FlashInfer's planner directly (``_DirectPlan``)."""

    def __init__(self) -> None:
        self._direct = _DirectPlan()

    @abstractmethod
    def _direct_planner(self, **plan_kwargs) -> tuple[list, tuple[int | None, ...]] | None:
        """FlashInfer's planner arguments the full plan with ``plan_kwargs``
        left, fixed but for the per-step ones, and where those go; None
        where it resolved to a path ``_plan_direct`` doesn't reproduce.
        Restating them is what vLLM and SGLang do too, on a pinned FlashInfer
        (see ``DIRECT_PLAN_FLASHINFER_VERSIONS``)."""

    def _plan_full(self, key, **plan_kwargs) -> None:
        """FlashInfer's own ``plan``. It rewrites the wrapper state the direct
        planner restates, so that is dropped first and, for a ``key`` (a plan
        later steps may repeat directly), armed again off a plan that
        succeeded."""
        w = self.attn_wrapper
        self._direct.drop()
        rows = getattr(w, "_max_total_num_rows", None)
        try:
            self._workspace.plan(w.plan, **plan_kwargs)
        except Exception:
            if rows is None and getattr(w, "_max_total_num_rows", None) is not None:
                # A captured prefill plan keeps its first row count before it checks
                # the batch size (BatchPrefillWithPagedKVCacheWrapper.plan, FlashInfer
                # v0.7.2 flashinfer/prefill.py:2776-2786, AMD's v0.6.18+amd.2
                # flashinfer/rocm/prefill.py:2876-2886): a first plan that fails that
                # check must leave none for the next one
                w._max_total_num_rows = None
            raise
        self._pin_row_count()  # before the direct planner's arguments take the count
        if key is not None:
            self._direct.arm(key, self._direct_planner(**plan_kwargs))

    def _pin_row_count(self) -> None:
        # AMD's FlashInfer keeps a captured prefill wrapper's row count as a view
        # of the qo_indptr its first plan was given, and the staging buffer is
        # rewritten every plan. Later plans would then be partitioned for their
        # own row count, not the captured one.
        rows = getattr(self.attn_wrapper, "_max_total_num_rows", None)
        if isinstance(rows, torch.Tensor):
            self.attn_wrapper._max_total_num_rows = int(rows)


class FlashInferPrefillWrapper(_FlashInferPaged):
    """Batched prefill attention with paged KV cache.

    Wraps flashinfer.BatchPrefillWithPagedKVCacheWrapper with optional
    CUDA graph mode using static buffers. KV writes are the KVManager's job.

    Args:
        workspace_buffer: the `Workspace` it plans through, which grows to what a plan asks for
        num_qo_heads: number of query/output heads
        num_kv_heads: number of key/value heads
        head_dim: dimension per head
        page_size: KV cache page size
        batch_size: required for CUDA graph mode (max requests in batch)
        max_total_tokens: required for CUDA graph mode (max total new tokens across batch)
        max_num_pages: required for CUDA graph mode (max pages across all requests)
        device: torch device
        accelerator_graph: if True, pre-allocate static buffers for graph capture
    """

    # planned on the host: a resident step fills nothing of it in its graph
    plans_in_graph = False
    supports_gather_resident = False
    # a replay's lengths are fixed by the host plan
    supports_repeats = False

    def __init__(
        self,
        workspace_buffer: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int | None = None,
        max_total_tokens: int | None = None,
        max_num_pages: int | None = None,
        device: torch.device = torch.device("cuda"),
        accelerator_graph: bool = False,
        enable_nvtx: bool = False,
        backend: str = "auto",
        sm_scale: float | None = None,
    ):
        check_flashinfer_head_dim(head_dim, device)
        super().__init__()
        self.device = device
        self.accelerator_graph = accelerator_graph
        self.enable_nvtx = enable_nvtx
        self.batch_size = batch_size
        self.max_total_tokens = max_total_tokens
        self.sm_scale = sm_scale
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.dtype = None
        self._workspace = workspace_buffer

        import flashinfer

        self._qo_indptr_buf = None
        if self.accelerator_graph:
            assert batch_size is not None, "batch_size required for accelerator graph mode"
            assert max_total_tokens is not None, "max_total_tokens required for accelerator graph mode"
            assert max_num_pages is not None, "max_num_pages required for accelerator graph mode"

            # Pre-allocate static index buffers
            self._qo_indptr_buf = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=device
            )
            self._paged_kv_indptr_buf = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=device
            )
            self._paged_kv_indices_buf = torch.zeros(
                max_num_pages + batch_size, dtype=torch.int32, device=device
            )
            self._paged_kv_last_page_len_buf = torch.ones(
                batch_size, dtype=torch.int32, device=device
            )

            self.attn_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self._workspace.tensor,
                "NHD",
                use_cuda_graph=True,
                qo_indptr_buf=self._qo_indptr_buf,
                paged_kv_indptr_buf=self._paged_kv_indptr_buf,
                paged_kv_indices_buf=self._paged_kv_indices_buf,
                paged_kv_last_page_len_buf=self._paged_kv_last_page_len_buf,
                backend=backend,
            )

            # Static buffers for vectorized KV cache writes
            self.token_to_page = torch.zeros(
                max_total_tokens, dtype=torch.long, device=device
            )
            self.token_to_cache = torch.zeros(
                max_total_tokens, dtype=torch.long, device=device
            )
        else:
            self.attn_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self._workspace.tensor, "NHD", backend=backend
            )
            self.token_to_page = None
            self.token_to_cache = None

        self._total_tokens = 0
        # page-locked staging for an inline plan's host arrays (`_stage_pinned`)
        self._pinned: dict[str, torch.Tensor] = {}
        self._pinned_done = None

    def _stage_pinned(self, qo_indptr, kv_indptr, last_page_len, kv_lens, indices):
        """Copy the plan's host arrays into this wrapper's page-locked buffers,
        once the previous plan's copies out of them have landed."""
        if self._pinned_done is None:
            self._pinned_done = torch.cuda.Event()
        else:
            # a plan or more back on this wrapper's slot: long since done
            self._pinned_done.synchronize()
        if kv_lens is None:
            # FlashInfer's `get_seq_lens`, here so it is staged with the rest
            kv_lens = (kv_indptr[1:] - kv_indptr[:-1] - 1).clamp_min(0) * self.page_size \
                + last_page_len
        out = []
        for name, t in (
            ("qo", qo_indptr), ("kv", kv_indptr), ("last", last_page_len),
            ("lens", kv_lens), ("indices", indices),
        ):
            n = t.shape[0]
            buf = self._pinned.get(name)
            if buf is None or buf.shape[0] < n:
                buf = self._pinned[name] = torch.empty(
                    max(n, 2 * (buf.shape[0] if buf is not None else 0), 256),
                    dtype=torch.int32, pin_memory=True,
                )
            view = buf[:n]
            view.copy_(t)
            out.append(view)
        qo, kv, last, lens, idx = out
        # keep the fast row iteration FlashInfer's `max(seq_lens)` relies on
        from mstar.engine.resources.kv.plan import HostLens
        return qo, kv, last, lens.as_subclass(HostLens), idx.shape[0]

    @torch.compiler.disable
    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        causal: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs
    ):
        """Plan attention and compute KV write indices.

        ``window_left`` is the number of preceding positions each query sees;
        -1 is unbounded.

        In CUDA graph mode, updates static buffers via .copy_() so that
        the same GPU addresses are used during graph replay.

        Inputs may be on CPU — that's preferred because FlashInfer's
        ``BatchPrefillWithPagedKVCacheWrapper.plan`` does ``indptr.to("cpu")``
        / ``last_page_len.to("cpu")`` internally; passing GPU tensors there
        triggers a synchronous default-stream sync that drains the
        speculatively-queued next decode step. We let the inner plan
        consume them as CPU and async-H2D copy to the device for our own
        per-token bookkeeping below.
        """
        if self.accelerator_graph and paged_kv_indices.device.type != "cuda":
            # planned inline behind the step in flight, which a pageable copy
            # would wait for: stage page-locked, copy the indices in ourselves
            qo_indptr, paged_kv_indptr, paged_kv_last_page_len, kv_lens, n = (
                self._stage_pinned(
                    qo_indptr, paged_kv_indptr, paged_kv_last_page_len,
                    kv_lens, paged_kv_indices,
                )
            )
            try:
                self._plan_staged(
                    qo_indptr, paged_kv_indptr, self._pinned["indices"][:n],
                    paged_kv_last_page_len, kv_lens, causal, dtype, window_left,
                )
            finally:
                # also on a raise: copies already issued still read the pinned buffers
                self._pinned_done.record()
            return
        self.dtype = dtype
        # not a staged plan: none a later step repeats directly
        self._plan_full(
            None,
            qo_indptr=qo_indptr,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=paged_kv_indices,
            paged_kv_last_page_len=paged_kv_last_page_len,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_qk=self.head_dim,
            page_size=self.page_size,
            causal=causal,
            q_data_type=dtype,
            sm_scale=self.sm_scale,
            # host lengths, so plan neither rebuilds them nor copies pageable ones
            seq_lens=kv_lens,
            window_left=window_left,
        )

        # Allow the qo_indptr to be accessible by BatchedCacheManager.get_qo_indptr_buf,
        # even if we're not in a cuda graph
        if not self.accelerator_graph:
            # TODO: take the cuda version as a kwarg
            if qo_indptr.device.type != "cuda":
                qo_indptr = qo_indptr.to(self.device, non_blocking=True)
            self._qo_indptr_buf = qo_indptr

    def _plan_staged(
        self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
        kv_lens, causal: bool, dtype: torch.dtype, window_left: int = -1,
    ) -> None:
        """Plan a captured wrapper from page-locked int32 host arrays, which
        the caller keeps unchanged until this plan's copies have landed."""
        n = paged_kv_indices.shape[0]
        self.dtype = dtype
        key = (dtype, causal, window_left)
        if self._direct.serves(key):
            self._plan_direct(
                qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, kv_lens,
            )
            return
        self._paged_kv_indices_buf[:n].copy_(paged_kv_indices, non_blocking=True)
        self._plan_full(
            key,
            qo_indptr=qo_indptr,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=self._paged_kv_indices_buf[:n],
            paged_kv_last_page_len=paged_kv_last_page_len,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_qk=self.head_dim,
            page_size=self.page_size,
            causal=causal,
            q_data_type=dtype,
            sm_scale=self.sm_scale,
            seq_lens=kv_lens,
            window_left=window_left,
        )

    def _direct_planner(self, *, causal: bool, **_) -> tuple[list, tuple[int, ...]] | None:
        """The host indptrs and lengths go at 3-5, on the one path
        ``_plan_direct`` reproduces (``_prefill_plan_is_direct``)."""
        w = self.attn_wrapper
        if not _prefill_plan_is_direct(w):
            return None
        args = [
            w._float_workspace_buffer, w._int_workspace_buffer, w._pin_memory_int_workspace_buffer,
            None, None, None,
            w._max_total_num_rows, w._fixed_batch_size,
            self.num_qo_heads, self.num_kv_heads, self.page_size, True,
            self.head_dim, self.head_dim,
            causal,
            -1,  # window_left
        ]
        if w._backend == "fa2":
            args += [
                -1,  # fixed_split_size
                False,  # disable_split_kv (FlashInfer sets it for an NVFP4 KV only)
                0,  # num_colocated_ctas
                0,  # uniform_q_len
            ]
        return args, (3, 4, 5)

    def _plan_direct(self, qo_indptr, kv_indptr, indices, last_page_len, kv_lens) -> None:
        """What FlashInfer's ``plan`` does per step on the path
        ``_direct_planner`` checked: its checks, the four index copies into
        the captured buffers, the per-step lengths it keeps, then its planner.
        Not its ``_kv_lens_buffer`` copy, which fa2/fa3 do not read (nor does
        AMD's fa2 paged run, which takes it and drops it)."""
        w = self.attn_wrapper
        n = indices.shape[0]
        qo = qo_indptr.numpy()
        total = int(qo[-1])
        if n > w._paged_kv_indices_buf.shape[0]:
            raise ValueError("more page indices than the captured buffer holds")
        if total > w._max_total_num_rows:
            raise ValueError(
                f"{total} query rows in a wrapper captured for {w._max_total_num_rows}"
            )
        w._qo_indptr_buf.copy_(qo_indptr, non_blocking=True)
        w._paged_kv_indptr_buf.copy_(kv_indptr, non_blocking=True)
        w._paged_kv_last_page_len_buf.copy_(last_page_len, non_blocking=True)
        w._paged_kv_indices_buf[:n].copy_(indices, non_blocking=True)
        if _checked_flashinfer().keeps_qo_indptr_last:
            w._qo_indptr_last = total
        w._max_q_len = int((qo[1:] - qo[:-1]).max())
        w._max_kv_len = int(kv_lens.numpy().max())
        self._direct.plan(w, qo_indptr, kv_indptr, kv_lens)

    @torch.compiler.disable
    def run(
        self, q: torch.Tensor, kv_cache_layer: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run planned batched prefill attention.

        Args:
            q: [total_tokens, num_qo_heads, head_dim]
            kv_cache_layer: [max_pages, 2, page_size, num_kv_heads, head_dim]
                (single layer slice of the full KV cache), or its ``(k, v)``
            return_lse: also return each query row's log-sum-exp of its scaled scores
        Returns:
            output: [total_tokens, num_qo_heads, head_dim], and with ``return_lse``
            the log-sum-exp [total_tokens, num_qo_heads], fp32, natural log
        """
        if not return_lse:
            return self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer)
        return self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer, return_lse=True, lse_base="ln")


class FlashInferDecodeWrapper(_FlashInferPaged):
    """Batched decode attention with paged KV cache.

    Optimized for the common decode case where each request appends
    exactly 1 new token. Uses BatchDecodeWithPagedKVCacheWrapper.

    Args:
        workspace_buffer: FlashInfer workspace
        num_qo_heads: number of query/output heads
        num_kv_heads: number of key/value heads
        head_dim: dimension per head
        page_size: KV cache page size
        batch_size: required for CUDA graph mode (max requests in batch)
        max_num_pages: required for CUDA graph mode (max pages across all requests)
        device: torch device
        accelerator_graph: if True, pre-allocate static buffers for graph capture
        use_tensor_cores: run decode on the prefill kernel's tensor-core path
    """

    # the host still plans FlashInfer's schedule (`supports_gather_resident`)
    plans_in_graph = False

    @property
    def supports_repeats(self) -> bool:
        """Whether the captured kernels see each replay's lengths: the tensor-core
        kernel with paged arrays its graph builds, its schedule planned for the
        step's last replay (`resident_gather`)."""
        return self.supports_gather_resident and self.lengths_move

    def __init__(
        self,
        workspace_buffer: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int | None = None,
        max_num_pages: int | None = None,
        device: torch.device = torch.device("cuda"),
        accelerator_graph: bool = False,
        enable_nvtx: bool = False,
        backend: str = "auto",
        use_tensor_cores: bool = True,
        sm_scale: float | None = None,
    ):
        check_flashinfer_head_dim(head_dim, device)
        super().__init__()
        self.device = device
        self.accelerator_graph = accelerator_graph
        self.enable_nvtx = enable_nvtx
        self.batch_size = batch_size
        self.sm_scale = sm_scale
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.dtype = None
        self._workspace = workspace_buffer

        import flashinfer

        if self.accelerator_graph:
            assert batch_size is not None, "batch_size required for accelerator graph mode"
            assert max_num_pages is not None, "max_num_pages required for accelerator graph mode"

            self._paged_kv_indptr_buf = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=device
            )
            # one index per resident page, plus one SINK_PAGE per padding row
            # (a full arena under a wide bucket needs the extra `batch_size`)
            self._paged_kv_indices_buf = torch.zeros(
                max_num_pages + batch_size, dtype=torch.int32, device=device
            )
            self._paged_kv_last_page_len_buf = torch.ones(
                batch_size, dtype=torch.int32, device=device
            )

            self.attn_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._workspace.tensor,
                "NHD",
                use_cuda_graph=True,
                use_tensor_cores=use_tensor_cores,
                paged_kv_indptr_buffer=self._paged_kv_indptr_buf,
                paged_kv_indices_buffer=self._paged_kv_indices_buf,
                paged_kv_last_page_len_buffer=self._paged_kv_last_page_len_buf,
                backend=backend,
            )
        else:
            self.attn_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._workspace.tensor, "NHD",
                use_tensor_cores=use_tensor_cores,
                backend=backend,
            )

    def plan(
        self,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs
    ):
        """Plan decode attention and compute KV write locations.

        For decode, each request appends exactly 1 token. The write
        location is the last page at position = last_page_len (before
        the append; after append it becomes last_page_len).
        ``window_left`` is as in the prefill wrapper's ``plan``.

        Inputs may be on CPU; see prefill wrapper's plan docstring.
        """
        n_req = paged_kv_indptr.shape[0] - 1
        if (
            self.accelerator_graph and paged_kv_indices.device.type != "cuda"
            and paged_kv_indices.is_pinned()
        ):
            # FlashInfer copies host indices with a blocking copy; page-locked
            # indices (the KV plan's ring, MSTAR_KV_PINNED_INDPTRS) go in one
            # non-blocking copy into its own buffer instead, and its copy_ of
            # that buffer onto itself is a no-op. Pageable indices keep
            # FlashInfer's path, so the knob is a full toggle.
            n = paged_kv_indices.shape[0]
            self._paged_kv_indices_buf[:n].copy_(paged_kv_indices, non_blocking=True)
            paged_kv_indices = self._paged_kv_indices_buf[:n]

        # FlashInfer builds its planner for the indptr's dtype
        key = (dtype, window_left, paged_kv_indptr.dtype)
        # plan() takes any other inputs: it copies them to the host
        if self._direct.serves(key) and self._on_host(paged_kv_indptr, kv_lens):
            self._plan_direct(paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, kv_lens)
            return

        if self.enable_nvtx:
            from mstar.utils.profiler import range_pop, range_push

            range_push("flashinfer.decode.plan_inner", synchronize=False)
        try:
            self._plan_full(
                # only a captured plan given host lengths arms the direct path
                key if self.accelerator_graph and kv_lens is not None else None,
                indptr=paged_kv_indptr,
                indices=paged_kv_indices,
                last_page_len=paged_kv_last_page_len,
                num_qo_heads=self.num_qo_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                page_size=self.page_size,
                q_data_type=dtype,
                sm_scale=self.sm_scale,
                # host lengths, so plan skips rebuilding them (`get_seq_lens`)
                seq_lens=kv_lens,
                window_left=window_left,
            )
        finally:
            if self.enable_nvtx:
                range_pop(synchronize=False)

        self._n_req = n_req
        self.dtype = dtype

    @property
    def lengths_move(self) -> bool:
        """Whether a plan for longer rows still serves shorter ones, the lengths
        moving between replays: the tensor-core kernel takes a row's length off
        ``last_page_len`` at run time and clamps each planned chunk to it. A plan
        fixes only pages and chunks. The CUDA-core kernel's chunk size underflows
        on a chunk past the row's end."""
        return _decode_direct_variant(self.attn_wrapper) == _TENSOR_CORE_DECODE

    @staticmethod
    def _on_host(indptr: torch.Tensor, kv_lens: torch.Tensor | None) -> bool:
        """Whether the direct path can hand the planner these as they are. It
        reads the indptr by raw pointer on the host (as the index type in the
        direct planner's key); the lengths, which it doesn't read, go as
        plan() passes them, host int32, so the arguments are plan()'s own."""
        return (
            kv_lens is not None and kv_lens.dtype == torch.int32 and kv_lens.device.type == "cpu"
            and indptr.device.type == "cpu"
        )

    def _direct_planner(self, *, indptr: torch.Tensor, **_) -> tuple[list, tuple[int | None, ...]] | None:
        """The indptr goes at 3 and no lengths for CUDA-core decode, at 4 and
        the lengths at 5 for tensor-core, on the paths ``_plan_direct``
        reproduces (``_decode_direct_variant``). As FlashInfer's own
        ``fast_decode_plan``, the direct path sets no per-step state but the
        plan."""
        w = self.attn_wrapper
        n_req = indptr.shape[0] - 1
        variant = _decode_direct_variant(w)
        if variant is None:
            return None
        if variant == _CUDA_CORE_DECODE:
            return [
                w._float_workspace_buffer, w._int_workspace_buffer, w._pin_memory_int_workspace_buffer,
                None,  # indptr
                n_req, self.num_qo_heads, self.num_kv_heads, self.page_size, True,
                -1,  # window_left
                0.0,  # logits_soft_cap
                self.head_dim, self.head_dim,
                torch.empty(0, dtype=w._cached_q_data_type),
                torch.empty(0, dtype=w._cached_kv_data_type),
            ], (3, None)
        from flashinfer.utils import _get_range_buf

        return [
            w._float_workspace_buffer, w._int_workspace_buffer, w._pin_memory_int_workspace_buffer,
            _get_range_buf(n_req + 1, "cpu"), None, None,
            n_req, n_req, self.num_qo_heads, self.num_kv_heads, self.page_size, True,
            self.head_dim, self.head_dim,
            False,  # causal
            -1,  # window_left
            -1,  # fixed_split_size
            False,  # disable_split_kv
            0,  # num_colocated_ctas
            0,  # uniform_q_len
        ], (4, 5)

    def _plan_direct(self, indptr, indices, last_page_len, kv_lens) -> None:
        """What FlashInfer's ``plan`` does per step on the path
        ``_direct_planner`` checked: the three index copies into the captured
        buffers, then its planner."""
        w = self.attn_wrapper
        n = indices.shape[0]
        if n > w._paged_kv_indices_buf.shape[0]:
            raise ValueError("more page indices than the captured buffer holds")
        w._paged_kv_indptr_buf.copy_(indptr, non_blocking=True)
        w._paged_kv_last_page_len_buf.copy_(last_page_len, non_blocking=True)
        dst = w._paged_kv_indices_buf[:n]
        if indices.data_ptr() != dst.data_ptr():
            dst.copy_(indices, non_blocking=indices.device == dst.device)
        self.plan_schedule(indptr, kv_lens)

    @property
    def supports_gather_resident(self) -> bool:
        """Whether a resident step can fill this wrapper's paged arrays in its
        graph (``gather_resident``) and leave the host only the schedule:
        ``plan_schedule`` stands for a full plan once the first plan took the
        path ``_plan_direct`` reproduces, on a FlashInfer build where resident
        steps (and the repeats that need them) were checked
        (``CheckedFlashInfer.resident``)."""
        return self._direct.args is not None and _checked_flashinfer().resident

    def plan_schedule(self, indptr: torch.Tensor, kv_lens: torch.Tensor) -> None:
        """FlashInfer's planner alone, from the host indptr and lengths, for a
        captured wrapper whose paged arrays its graph writes (``gather_resident``)."""
        w = self.attn_wrapper
        if self._direct.args is None:
            raise RuntimeError("a schedule-only plan needs a full plan on the direct path first; "
                               "this wrapper's last full plan failed or left it")
        # it stands for a full plan of the wrapper's dtype, unwindowed (the only kind that arms)
        if not (self._direct.serves((self.dtype, -1, indptr.dtype)) and self._on_host(indptr, kv_lens)):
            lens = "no lengths" if kv_lens is None else f"{kv_lens.dtype} lengths on {kv_lens.device}"
            index_dtype = self._direct.key[2]
            raise ValueError(
                f"a schedule-only plan takes host int32 lengths and a host {index_dtype} indptr, "
                f"got {lens} and a {indptr.dtype} indptr on {indptr.device}"
            )
        if int(indptr[-1]) > w._paged_kv_indices_buf.shape[0]:
            raise ValueError("more page indices than the captured buffer holds")
        self._direct.plan(w, indptr, kv_lens)

    def gather_resident(
        self, store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, stride: int, block_col: int,
        appends: bool = True,
    ) -> None:
        """Inside a resident step's capture: the paged arrays of this step's
        rows, off the tables, into the buffers the captured kernel reads. Each
        row reads its stored length, plus the step's token if ``appends``."""
        w = self.attn_wrapper
        bs = slots.numel()
        _resident_decode_arrays_kernel[(bs,)](
            slots, kv_len, store,
            w._paged_kv_indptr_buf, w._paged_kv_indices_buf, w._paged_kv_last_page_len_buf,
            w._paged_kv_indices_buf.shape[0], bs,
            STRIDE=stride, BLOCK=block_col, PAGE=self.page_size,
            ROWS_P2=triton.next_power_of_2(bs), APPENDS=int(appends), num_warps=1,
        )

    @torch.compiler.disable
    def run(
        self, q: torch.Tensor, kv_cache_layer: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run planned batched decode attention.

        Args:
            q: [n_req, num_qo_heads, head_dim]
            kv_cache_layer: [max_pages, 2, page_size, num_kv_heads, head_dim], or its ``(k, v)``
            return_lse: as for the prefill wrapper's ``run``
        Returns:
            output: [n_req, num_qo_heads, head_dim], and with ``return_lse`` the
            log-sum-exp [n_req, num_qo_heads], fp32, natural log
        """
        if not return_lse:
            return self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer)
        out, lse = self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer, return_lse=True)
        # the decode wrapper has no lse_base: its kernels (fa2, on either core type) report base 2
        return out, lse * math.log(2)


@triton.jit
def _gather_block_rows_kernel(
    slots_ptr, kv_len_ptr, store_ptr, table_ptr, lens_ptr,
    STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr, WIDTH: tl.constexpr,
):
    i = tl.program_id(0)
    n = tl.load(kv_len_ptr + i) + 1
    tl.store(lens_ptr + i, n.to(tl.int32))
    row = tl.load(slots_ptr + i) * STRIDE + BLOCK
    pages = (n + PAGE - 1) // PAGE
    for start in tl.range(0, pages, 32):
        cols = start + tl.arange(0, 32)
        keep = cols < pages
        values = tl.load(store_ptr + row + cols, mask=keep, other=0)
        tl.store(table_ptr + i * WIDTH + cols, values.to(tl.int32), mask=keep)


@triton.jit
def _resident_decode_arrays_kernel(
    slots_ptr, kv_len_ptr, store_ptr, indptr_ptr, indices_ptr, last_page_len_ptr, capacity, num_rows,
    STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr, ROWS_P2: tl.constexpr, APPENDS: tl.constexpr,
):
    # one program a row; its first index is the page count of the rows before it.
    # A row reads its stored length, plus the step's token if it appends one, and
    # at least the one token of its sink page.
    i = tl.program_id(0)
    rows = tl.arange(0, ROWS_P2)
    lens = tl.maximum(tl.load(kv_len_ptr + rows, mask=rows < num_rows, other=0) + APPENDS, 1)
    counts = (lens - 1) // PAGE + 1
    start = tl.sum(tl.where(rows < i, counts, 0))
    n = tl.maximum(tl.load(kv_len_ptr + i) + APPENDS, 1)
    pages = (n - 1) // PAGE + 1
    if i == 0:
        tl.store(indptr_ptr, 0)
    tl.store(indptr_ptr + i + 1, (start + pages).to(tl.int32))
    tl.store(last_page_len_ptr + i, (n - (pages - 1) * PAGE).to(tl.int32))
    row = tl.load(slots_ptr + i) * STRIDE + BLOCK
    for at in tl.range(0, pages, 32):
        cols = at + tl.arange(0, 32)
        keep = (cols < pages) & (start + cols < capacity)
        values = tl.load(store_ptr + row + cols, mask=keep, other=0)
        tl.store(indices_ptr + start + cols, values.to(tl.int32), mask=keep)


class FmhaDecodeWrapper:
    """Captured decode attention on FlashInfer's trtllm-gen fmha kernel.

    Runs the paged pages as they are (NHD, through strided views) from a block
    table this wrapper owns, so a replay reads whatever the last plan staged:
    a capture holds the table's and the lengths' addresses, and its batch size
    and ``max_seq_len`` pick the kernel. There is no per-step FlashInfer plan.
    """

    # a resident step fills its table and lengths in its graph (`gather_resident`), with no
    # host plan at all; `supports_gather_resident` is the paged wrappers' half-way case
    plans_in_graph = True
    supports_gather_resident = False
    # its graph plans it whole, so a replay sees its own lengths
    supports_repeats = True

    def __init__(
        self,
        workspace_buffer: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        sm_scale: float | None = None,
    ):
        from flashinfer.utils import (
            _get_trtllm_gen_multi_ctas_kv_counter_buffer,
            get_device_sm_count,
        )

        check_flashinfer_head_dim(head_dim, device)
        self.batch_size = batch_size
        self.dtype = torch.bfloat16
        self._workspace = workspace_buffer.tensor
        self._num_kv_heads = num_kv_heads
        self._page_size = page_size
        self._scale = head_dim ** -0.5 if sm_scale is None else sm_scale
        self._window_left = -1
        # a row's pages sit at [row, 0..], stride the widest row a request can reach
        self._max_seq_len = -(-max_seq_len // page_size) * page_size
        width = self._max_seq_len // page_size + 1
        self._table = torch.zeros((batch_size, width), dtype=torch.int32, device=device)
        self._lens = torch.ones(batch_size, dtype=torch.int32, device=device)
        # the kernel resets these itself at the end of every launch
        self._counters = _get_trtllm_gen_multi_ctas_kv_counter_buffer(
            batch_size, num_qo_heads, get_device_sm_count(device), device,
        )
        on_gpu = device.type == "cuda"
        self._pinned_table = torch.zeros_like(self._table, device="cpu", pin_memory=on_gpu)
        self._pinned_lens = torch.ones_like(self._lens, device="cpu", pin_memory=on_gpu)
        self._table_np = self._pinned_table.numpy()
        self._lens_np = self._pinned_lens.numpy()
        self._rows = np.arange(batch_size, dtype=np.int64)
        # set once the previous plan's copies out of the staging buffers are issued
        self._done = torch.cuda.Event() if on_gpu else None
        self._planned = False

    def plan(
        self,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs,
    ):
        n_req = paged_kv_indptr.shape[0] - 1
        if n_req != self.batch_size:
            raise ValueError(
                f"FmhaDecodeWrapper: {n_req} rows planned, captured for {self.batch_size}"
            )
        if self._done is not None and self._planned:
            # this wrapper's previous plan, a step or more back: long since done
            self._done.synchronize()
        indptr = paged_kv_indptr.numpy()
        pages = np.diff(indptr)
        row = np.repeat(self._rows, pages)
        self._table_np[row, np.arange(len(row)) - indptr[row]] = paged_kv_indices.numpy()
        self._lens_np[:] = (
            np.asarray(kv_lens) if kv_lens is not None
            else np.maximum(pages - 1, 0) * self._page_size + paged_kv_last_page_len.numpy()
        )
        self._table.copy_(self._pinned_table, non_blocking=True)
        self._lens.copy_(self._pinned_lens, non_blocking=True)
        if self._done is not None:
            self._done.record()
        self._planned = True
        self.dtype = dtype
        self._window_left = window_left

    def gather_resident(
        self, store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, stride: int, block_col: int,
    ) -> None:
        """Inside a resident step's capture: this step's rows off the tables,
        into the table and lengths the kernel holds the addresses of. Only the
        columns a row reads; the rest of the table is never looked at."""
        _gather_block_rows_kernel[(self.batch_size,)](
            slots, kv_len, store, self._table, self._lens,
            STRIDE=stride, BLOCK=block_col, PAGE=self._page_size, WIDTH=self._table.shape[1], num_warps=1,
        )

    @torch.compiler.disable
    def run(self, q: torch.Tensor, kv_cache_layer: torch.Tensor) -> torch.Tensor:
        """``q`` is ``[batch, num_qo_heads, head_dim]``, ``kv_cache_layer``
        ``[max_pages, 2, page_size, num_kv_heads, head_dim]``."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        return trtllm_batch_decode_with_kv_cache(
            query=q.to(self.dtype),
            kv_cache=(
                kv_cache_layer[:, 0].transpose(1, 2),
                kv_cache_layer[:, 1].transpose(1, 2),
            ),
            workspace_buffer=self._workspace,
            block_tables=self._table,
            seq_lens=self._lens,
            max_seq_len=self._max_seq_len,
            bmm1_scale=self._scale,
            bmm2_scale=1.0,
            window_left=self._window_left,
            out_dtype=self.dtype,
            multi_ctas_kv_counter_buffer=self._counters,
        )

    def has_kernel(self, head_dim: int, num_qo_heads: int) -> bool:
        """One launch over one sink-sized page, on this wrapper's own settings:
        trtllm-gen ships a kernel per geometry and fetches it at first use, so
        a missing or unreachable one surfaces here rather than mid-capture."""
        device = self._table.device
        q = torch.zeros(
            (self.batch_size, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device,
        )
        page = torch.zeros(
            (1, 2, self._page_size, self._num_kv_heads, head_dim),
            dtype=torch.bfloat16, device=device,
        )
        try:
            self.run(q, page)
        except (RuntimeError, ValueError, AssertionError) as exc:
            logger.warning(
                "no trtllm-gen fmha decode kernel for head_dim %d, %d q heads, %d kv "
                "heads, page %d, batch %d (%s); this bucket keeps the paged decode kernel",
                head_dim, num_qo_heads, self._num_kv_heads, self._page_size,
                self.batch_size, str(exc)[:200],
            )
            return False
        return True


def fmha_decode_applies(device: torch.device) -> bool:
    """trtllm-gen's fmha kernels are built for Blackwell's compute capability
    10.x; everything else keeps the paged decode kernel."""
    capability = current_platform.cuda_capability(device) if device.type == "cuda" else None
    return capability is not None and capability[0] == 10


class FlashInferMixedWrapper:
    """A step mixing one-token rows (decode) with prompt rows, on two plans.

    The engine orders a split walk's rows decode first (``CombinedSplit``),
    so the step's leading run of one-token rows is its first tokens, row i
    token i. The decode half plans the bucket's ``batch_size`` rows: a row of
    the run attends its own pages, and any other reads the sink page and its
    output is dropped (with tensor cores those rows get no query, except the
    last, which takes the rest of the half's ``batch_size`` tokens). The
    prefill wrapper takes every token: the run as one row on the sink page,
    at most ``max_prefill_rows`` prompt rows, and a sink-page tail row over
    the bucket's padding. Both read the step's queries in place, at static
    shapes, and the decode outputs overwrite the run's.

    A mixed step plans inline on the gpu thread, behind the step in flight,
    so every host array is staged page-locked: this wrapper's own and the
    CUDA-core decode half's in its buffers, the prefill wrapper's and the
    tensor-core half's in theirs (``_stage_pinned``).
    """

    # planned on the host: a resident step fills nothing of it in its graph
    plans_in_graph = False
    supports_gather_resident = False
    # a replay's lengths are fixed by the host plan
    supports_repeats = False

    def __init__(
        self,
        decode_workspace: Workspace,
        prefill_workspace: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int,
        max_total_tokens: int,
        max_num_pages: int,
        max_prefill_rows: int,
        device: torch.device,
        backend: str = "auto",
        # the decode half's; see `FlashInferDecodeWrapper`
        use_tensor_cores: bool = True,
        decode_wrapper: "FmhaDecodeWrapper | None" = None,
        sm_scale: float | None = None,
    ):
        from mstar.engine.resources.kv.plan import SINK_PAGE

        self._sink_page = SINK_PAGE
        self._page_size = page_size
        self._bs = batch_size
        self._tokens = max_total_tokens
        self._max_prefill_rows = max_prefill_rows
        self._device = device
        kv = dict(
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, page_size=page_size, device=device, backend=backend,
            sm_scale=sm_scale,
        )
        self._tensor_cores = use_tensor_cores and decode_wrapper is None
        if decode_wrapper is not None:
            # every row of the bucket gets a query, the ones outside the run on
            # the sink page
            self._decode = decode_wrapper
        elif use_tensor_cores:
            # The kernel FlashInfer's tensor-core decode runs (FA2 paged
            # prefill), planned with this step's qo_indptr: its KV split budget
            # (2 CTAs per SM over the KV heads) charges each row with a query,
            # so the rows outside the run take none, where the decode wrapper
            # gives each one token. One row carries the outside rows' tokens.
            self._decode = FlashInferPrefillWrapper(
                workspace_buffer=decode_workspace, batch_size=batch_size,
                max_total_tokens=batch_size, max_num_pages=max_num_pages,
                accelerator_graph=True,
                **{**kv, "backend": "fa2" if backend == "auto" else backend},
            )
        else:
            self._decode = FlashInferDecodeWrapper(
                workspace_buffer=decode_workspace, batch_size=batch_size,
                max_num_pages=max_num_pages, accelerator_graph=True,
                use_tensor_cores=False, **kv,
            )
        # a row ahead of the prompt rows takes the decode run's tokens, and one
        # behind them the bucket's padding (see `plan`)
        self._prefill = FlashInferPrefillWrapper(
            workspace_buffer=prefill_workspace, batch_size=max_prefill_rows + 2,
            max_total_tokens=max_total_tokens, max_num_pages=max_num_pages,
            accelerator_graph=True, **kv,
        )
        self._dec_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        # the whole step's qo_indptr, which `select_last_hidden` reads
        self._qo_indptr_buf = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        self._pinned: dict[str, torch.Tensor] = {}
        self._done = None
        self.dtype = torch.bfloat16

    def _pin(self, name: str, values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        """``values`` in this wrapper's page-locked buffer ``name``."""
        n = len(values)
        buf = self._pinned.get(name)
        if buf is None or buf.shape[0] < n:
            buf = self._pinned[name] = torch.empty(
                max(n, 256, 2 * (buf.shape[0] if buf is not None else 0)),
                dtype=dtype, pin_memory=True,
            )
        view = buf[:n]
        view.numpy()[:] = values
        return view

    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        causal: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs,
    ):
        from mstar.engine.resources.kv.plan import HostLens

        self.dtype = dtype
        if self._done is None:
            self._done = torch.cuda.Event()
        else:
            # this wrapper's previous plan, a step or more back: long since done
            self._done.synchronize()

        qo = qo_indptr.numpy().astype(np.int64)
        kvp = paged_kv_indptr.numpy().astype(np.int64)
        idx = paged_kv_indices.numpy()
        last = paged_kv_last_page_len.numpy()
        npages = np.diff(kvp)
        lens = (
            np.asarray(kv_lens, dtype=np.int64) if kv_lens is not None
            # FlashInfer's `get_seq_lens`
            else np.maximum(npages - 1, 0) * self._page_size + last
        )
        spans = np.diff(qo)
        rows = len(spans)
        tokens = max(self._tokens, int(qo[-1]))
        one = spans == 1  # a one-token row is a decode query, state or not
        run = rows if one.all() else int(np.argmin(one))
        prompt = run + np.flatnonzero(spans[run:] > 0)
        if len(prompt) > self._max_prefill_rows:
            raise RuntimeError(
                f"FlashInferMixedWrapper: {len(prompt)} prompt rows in a step "
                f"captured for {self._max_prefill_rows}. Possible causes: the "
                "scheduler let in more than max_rows_in_combined allows, a decode "
                "row behind a prompt row (a broken row order), or a CombinedSplit "
                "that leaves out a multi-token walk"
            )
        dec = np.arange(rows) < run

        # decode: every row of the bucket; a row outside the run reads one
        # token of the sink page, and its output is dropped
        cnt = np.where(dec, npages, 1)
        d_indptr = np.zeros(rows + 1, dtype=np.int32)
        np.cumsum(cnt, out=d_indptr[1:])
        d_indices = np.full(int(d_indptr[-1]), self._sink_page, dtype=np.int32)
        page_row = np.repeat(np.arange(rows), npages)
        keep = dec[page_row]
        within = np.arange(len(idx)) - kvp[page_row]
        d_indices[d_indptr[page_row[keep]] + within[keep]] = idx[keep]
        d_last = np.where(dec, last, 1).astype(np.int32)
        d_lens = np.where(dec, lens, 1).astype(np.int32)

        # prefill: a sink-page row over the run's tokens, the prompt rows,
        # empty padding rows, then a sink-page row over the bucket's padding,
        # so qo_indptr ends at the token count FlashInfer checks
        pad = self._max_prefill_rows - len(prompt)
        tail = tokens - run - int(spans[prompt].sum())

        def sink_row(n):
            n = max(n, 1)
            pages = -(-n // self._page_size)
            return pages, n - (pages - 1) * self._page_size, n

        lead_pages, lead_last, lead_kv = sink_row(run)
        tail_pages, tail_last, tail_kv = sink_row(tail)
        p_spans = np.concatenate([[run], spans[prompt], np.zeros(pad, dtype=np.int64), [tail]])
        p_qo = np.zeros(self._max_prefill_rows + 3, dtype=np.int32)
        np.cumsum(p_spans, out=p_qo[1:])
        p_cnt = np.concatenate([[lead_pages], npages[prompt], np.ones(pad, dtype=np.int64), [tail_pages]])
        p_kvp = np.zeros(self._max_prefill_rows + 3, dtype=np.int32)
        np.cumsum(p_cnt, out=p_kvp[1:])
        p_idx = np.concatenate(
            [np.full(lead_pages, self._sink_page, dtype=idx.dtype)]
            + [idx[kvp[r]:kvp[r + 1]] for r in prompt]
            + [np.full(pad + tail_pages, self._sink_page, dtype=idx.dtype)]
        ).astype(np.int32)
        p_last = np.concatenate([[lead_last], last[prompt], np.ones(pad), [tail_last]]).astype(np.int32)
        p_lens = np.concatenate([[lead_kv], lens[prompt], np.ones(pad), [tail_kv]]).astype(np.int32)

        try:
            self._dec_mask[:rows].copy_(self._pin("dec_mask", dec, torch.bool), non_blocking=True)
            self._qo_indptr_buf[: rows + 1].copy_(
                self._pin("qo", qo.astype(np.int32), torch.int32), non_blocking=True,
            )
            self._num_rows = rows

            if self._tensor_cores:
                # the run's rows one token each, and the last row the rest, so
                # qo_indptr ends at the row count FlashInfer checks
                d_qo = np.zeros(rows + 1, dtype=np.int32)
                d_qo[1 : run + 1] = np.arange(1, run + 1)
                d_qo[run + 1 :] = run
                d_qo[-1] = rows
                self._decode.plan(
                    qo_indptr=torch.from_numpy(d_qo),
                    paged_kv_indptr=torch.from_numpy(d_indptr),
                    paged_kv_indices=torch.from_numpy(d_indices),
                    paged_kv_last_page_len=torch.from_numpy(d_last),
                    kv_lens=torch.from_numpy(d_lens).as_subclass(HostLens),
                    causal=False, dtype=dtype, window_left=window_left,
                )
            else:
                self._decode.plan(
                    paged_kv_indptr=self._pin("d_indptr", d_indptr, torch.int32),
                    paged_kv_indices=self._pin("d_indices", d_indices, torch.int32),
                    paged_kv_last_page_len=self._pin("d_last", d_last, torch.int32),
                    kv_lens=self._pin("d_lens", d_lens, torch.int32).as_subclass(HostLens),
                    dtype=dtype, window_left=window_left,
                )
            self._prefill.plan(
                qo_indptr=torch.from_numpy(p_qo),
                paged_kv_indptr=torch.from_numpy(p_kvp),
                paged_kv_indices=torch.from_numpy(p_idx),
                paged_kv_last_page_len=torch.from_numpy(p_last),
                kv_lens=torch.from_numpy(p_lens).as_subclass(HostLens),
                causal=causal, dtype=dtype, window_left=window_left,
            )
        finally:
            # also on a raise: copies already issued still read the pinned buffers
            self._done.record()

    @torch.compiler.disable
    def run(self, q: torch.Tensor, kv_cache_layer: torch.Tensor) -> torch.Tensor:
        n = self._num_rows
        rows = q[:n] if q.shape[0] >= n else torch.cat((q, q.new_zeros((n - q.shape[0], *q.shape[1:]))))
        out = self._prefill.run(q, kv_cache_layer)
        out_rows = self._decode.run(rows, kv_cache_layer)
        m = min(n, out.shape[0])
        out[:m] = torch.where(
            self._dec_mask[:m].view(-1, 1, 1), out_rows[:m].to(out.dtype), out[:m],
        )
        return out[: q.shape[0]]
