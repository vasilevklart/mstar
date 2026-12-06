"""Attention checks that need no GPU: the ragged wrappers' head-dimension
padding and custom op's manager registry, and the paged FlashInfer wrappers'
graph mode and direct planner, against stand-ins for FlashInfer's wrappers."""

import dataclasses
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mstar.engine.resources import (
    AttentionStep,
    RaggedAttentionConfig,
    RaggedCrossAttentionStep,
    Segment,
    StepContext,
)
from mstar.engine.resources.attn.ragged.dense import DenseRaggedManager
from mstar.engine.resources.attn.ragged.dense_wrappers import DenseRaggedPrefillWrapper
from mstar.engine.resources.attn.ragged.flashinfer import FlashInferRaggedCrossManager
from mstar.engine.resources.attn.ragged.wrappers import (
    SUPPORTED_HEAD_DIMS,
    FlashInferRaggedPrefillWrapper,
    padded_head_dim,
)
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.attn.wrappers import (
    FlashInferDecodeWrapper,
    FlashInferMixedWrapper,
    FlashInferPrefillWrapper,
)


@pytest.mark.parametrize(
    ("head_dim", "expected"), [(64, 64), (72, 128), (128, 128), (129, 256), (256, 256)]
)
def test_padded_head_dim_rounds_up(head_dim, expected):
    assert padded_head_dim(head_dim) == expected


def test_padded_head_dim_rejects_oversized():
    with pytest.raises(ValueError, match="exceeds the largest supported"):
        padded_head_dim(SUPPORTED_HEAD_DIMS[-1] + 1)


@pytest.mark.parametrize(
    ("wrapper_type", "native_name", "options"),
    [
        (
            FlashInferPrefillWrapper, "BatchPrefillWithPagedKVCacheWrapper",
            dict(page_size=16, batch_size=2, max_total_tokens=16, max_num_pages=4),
        ),
        (
            FlashInferDecodeWrapper, "BatchDecodeWithPagedKVCacheWrapper",
            dict(page_size=16, batch_size=2, max_num_pages=4),
        ),
        (
            FlashInferRaggedPrefillWrapper, "BatchPrefillWithRaggedKVCacheWrapper",
            dict(max_num_segments=2, max_total_tokens=16),
        ),
    ],
)
def test_accelerator_graph_flag_adapts_to_flashinfer_api(monkeypatch, wrapper_type, native_name, options):
    native = Mock(return_value=SimpleNamespace(plan=Mock()))
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(**{native_name: native}))
    wrapper = wrapper_type(
        workspace_buffer=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
        num_qo_heads=2, num_kv_heads=2, head_dim=64,
        device=torch.device("cpu"), accelerator_graph=True, **options,
    )

    assert wrapper.accelerator_graph
    assert native.call_args.kwargs["use_cuda_graph"] is True
    assert "accelerator_graph" not in native.call_args.kwargs


@pytest.mark.parametrize("accelerator_graph", [False, True])
@pytest.mark.parametrize("pinned_indices", [False, True])
def test_decode_plan_stages_pinned_indices_only_for_graphs(
    monkeypatch, accelerator_graph, pinned_indices,
):
    native = Mock(return_value=SimpleNamespace(plan=Mock()))
    monkeypatch.setitem(
        sys.modules, "flashinfer", SimpleNamespace(BatchDecodeWithPagedKVCacheWrapper=native),
    )
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: pinned_indices)
    wrapper = FlashInferDecodeWrapper(
        workspace_buffer=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
        num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16,
        batch_size=2, max_num_pages=4, device=torch.device("cpu"),
        accelerator_graph=accelerator_graph,
    )
    indices = torch.tensor([3, 1], dtype=torch.int32)
    wrapper.plan(
        paged_kv_indptr=torch.tensor([0, 1, 2], dtype=torch.int32),
        paged_kv_indices=indices,
        paged_kv_last_page_len=torch.tensor([1, 1], dtype=torch.int32),
    )
    planned_indices = wrapper.attn_wrapper.plan.call_args.kwargs["indices"]
    torch.testing.assert_close(planned_indices, indices)
    if accelerator_graph and pinned_indices:
        assert planned_indices.data_ptr() == wrapper._paged_kv_indices_buf.data_ptr()
    else:
        assert planned_indices is indices


def _i32(*values):
    return torch.tensor(values, dtype=torch.int32)


class _OnDevice:
    """A tensor as the wrappers see one on the accelerator: only its device differs."""

    device = torch.device("cuda")

    def __init__(self, tensor):
        self._tensor = tensor

    def __getattr__(self, name):
        return getattr(self._tensor, name)


class _AmdFa2Prefill:
    """AMD's FlashInfer build's paged prefill wrapper as far as a captured fa2
    plan goes: its plan's checks in its order (the first plan keeps the row
    count as a view of the qo_indptr it was given, then checks the batch size),
    the state ``run`` reads, and its 15-argument planner call. Each planner call
    is recorded as the planner took it, its workspaces by name."""

    def __init__(self, workspace, layout, *, qo_indptr_buf, paged_kv_indptr_buf, paged_kv_indices_buf,
                 paged_kv_last_page_len_buf, use_cuda_graph, backend):
        self._float_workspace_buffer = workspace
        self._int_workspace_buffer = self._pin_memory_int_workspace_buffer = None
        self._qo_indptr_buf, self._paged_kv_indptr_buf = qo_indptr_buf, paged_kv_indptr_buf
        self._paged_kv_indices_buf, self._paged_kv_last_page_len_buf = paged_kv_indices_buf, paged_kv_last_page_len_buf
        self.is_cuda_graph_enabled, self._backend = use_cuda_graph, "fa2"
        self._fixed_batch_size = qo_indptr_buf.shape[0] - 1
        self._jit_module = self._custom_mask_buf = self._prefix_len_ptr = self._max_total_num_rows = None
        self._window_left, self._logits_soft_cap, self._pos_encoding_mode = -1, 0.0, "NONE"
        self.full_plans = 0
        self.planner_calls: list[tuple] = []
        self._cached_module = SimpleNamespace(plan=self._record)

    def _record(self, *args):
        self.planner_calls.append(tuple(
            "float_workspace" if a is self._float_workspace_buffer
            else a.clone() if isinstance(a, torch.Tensor) else a
            for a in args
        ))
        return [0]

    def plan(self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, *, num_qo_heads,
             num_kv_heads, head_dim_qk, page_size, causal, q_data_type, seq_lens, window_left, **kwargs):
        self.full_plans += 1
        qo_host = qo_indptr.to("cpu")
        total = qo_host[-1]
        if self._max_total_num_rows is None:
            self._max_total_num_rows = total
        elif total > self._max_total_num_rows:
            raise ValueError("more rows than the wrapper was captured for")
        if qo_host.shape[0] - 1 != self._fixed_batch_size:
            raise ValueError("the batch size is fixed in cuda graph mode")
        self._cached_kv_data_type = q_data_type
        self._cached_module.plan(
            self._float_workspace_buffer, self._int_workspace_buffer, self._pin_memory_int_workspace_buffer,
            qo_host, paged_kv_indptr.to("cpu"), seq_lens.cpu().flatten(), self._max_total_num_rows or total,
            self._fixed_batch_size, num_qo_heads, num_kv_heads, page_size, self.is_cuda_graph_enabled,
            head_dim_qk, head_dim_qk, causal,
        )
        self._causal, self._window_left = causal, window_left


# what AMD's build binds to the planner arguments upstream's call has past its own 15
# (window_left, fixed_split_size, disable_split_kv, num_colocated_ctas, uniform_q_len)
_UPSTREAM_PLANNER_TAIL = (-1, -1, False, 0, 0)


def _assert_same_planner_args(full, direct):
    """The arguments FlashInfer's planner takes from a full plan and from the
    direct path, each as recorded: equal values, types, dtypes and devices."""
    if len(full) != len(direct):
        full, direct = (list(x) + list(_UPSTREAM_PLANNER_TAIL[len(x) - 15:]) for x in (full, direct))
    assert len(full) == len(direct)
    for i, (x, y) in enumerate(zip(full, direct, strict=True)):
        if isinstance(x, torch.Tensor):
            assert isinstance(y, torch.Tensor), f"planner argument {i}: {x!r} != {y!r}"
            assert (x.dtype, x.device, x.shape) == (y.dtype, y.device, y.shape), f"planner argument {i}"
            assert torch.equal(x, y), f"planner argument {i}: {x} != {y}"
        else:
            assert type(x) is type(y) and x == y, f"planner argument {i}: {x!r} != {y!r}"


@pytest.fixture
def amd_prefill(monkeypatch):
    """Captured prefill wrappers over ``_AmdFa2Prefill``, on ROCm's checked FlashInfer."""
    from mstar.engine.resources.attn import wrappers

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        __version__="0.6.18+amd.2", BatchPrefillWithPagedKVCacheWrapper=_AmdFa2Prefill,
    ))
    monkeypatch.setattr(wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: True))
    wrappers._checked_flashinfer.cache_clear()
    yield lambda: FlashInferPrefillWrapper(
        workspace_buffer=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
        num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16, batch_size=2,
        max_total_tokens=32, max_num_pages=8, device=torch.device("cpu"), accelerator_graph=True,
    )
    wrappers._checked_flashinfer.cache_clear()


def test_a_direct_prefill_plan_restates_a_full_plan(amd_prefill):
    """A captured wrapper's later plans skip FlashInfer's plan() and call its
    planner with what plan() would pass. One of those is the row count the
    wrapper was captured with: AMD's build keeps it as a view of the qo_indptr
    its first plan was given, here the staging buffer every plan rewrites, so
    the direct planner must take the count, not the view, or a shorter step is
    planned for its own rows (wrong output, as 266d7c9df6 found on ROCm)."""
    full, direct = amd_prefill(), amd_prefill()
    kv, last, lens, indices = _i32(0, 1, 2), _i32(16, 16), _i32(16, 16), _i32(3, 5)
    # each wrapper's staging buffer, rewritten in place for each plan, as `_stage_pinned` does
    staged = [(full, _i32(0, 0, 0)), (direct, _i32(0, 0, 0))]
    for step_qo in ((0, 16, 32), (0, 3, 5), (0, 7, 9)):
        full._direct.drop()  # forget the direct planner: a full FlashInfer plan
        for wrapper, qo in staged:
            qo.copy_(_i32(*step_qo))
            wrapper._plan_staged(qo, kv, indices, last, lens, causal=True, dtype=torch.bfloat16)
        a, b = full.attn_wrapper, direct.attn_wrapper
        assert b.full_plans == 1, "only a captured wrapper's first plan goes through plan()"
        _assert_same_planner_args(a.planner_calls[-1], b.planner_calls[-1])
    assert [int(call[6]) for call in b.planner_calls] == [32, 32, 32], "every plan is for the captured rows"


def test_a_full_plan_drops_the_direct_prefill_planner(amd_prefill):
    """A full plan rewrites the state ``run`` reads, such as whether the mask
    is causal. A captured wrapper planned causally on host indices, then
    without a mask on device ones (which plan() takes), then causally again
    must plan that last step in full: the direct planner restating the first
    plan would leave ``run`` unmasked, each query seeing the tokens after it."""
    wrapper = amd_prefill()
    w = wrapper.attn_wrapper
    batch = dict(qo_indptr=_i32(0, 16, 32), paged_kv_indptr=_i32(0, 1, 2), paged_kv_last_page_len=_i32(16, 16),
                 kv_lens=_i32(16, 16))
    indices = _i32(3, 5)

    def host_plan(causal):
        wrapper._plan_staged(batch["qo_indptr"], batch["paged_kv_indptr"], indices,
                             batch["paged_kv_last_page_len"], batch["kv_lens"], causal=causal, dtype=torch.bfloat16)

    host_plan(True)
    host_plan(True)
    assert w.full_plans == 1, "the second host plan should take the direct path"
    wrapper.plan(paged_kv_indices=_OnDevice(indices), causal=False, dtype=torch.bfloat16, **batch)
    assert (w.full_plans, w._causal) == (2, False)
    host_plan(True)
    assert w.full_plans == 3, "a plan after another full plan restates nothing"
    assert w._causal and w.planner_calls[-1][14] is True


def test_a_failed_first_prefill_plan_leaves_the_row_count_unset(amd_prefill):
    """FlashInfer keeps a first plan's row count before checking its batch
    size (AMD's build as a view of its staging buffer, 0.7.2 as an int). A
    first plan that fails there must leave no count behind, or the next valid
    plan is held to the failed one's."""
    wrapper = amd_prefill()
    staging = torch.zeros(8, dtype=torch.int32)
    kv, last, lens, indices = _i32(0, 1, 2), _i32(16, 16), _i32(16, 16), _i32(3, 5)
    staging[:2].copy_(_i32(0, 4))  # one row of the wrapper's two
    with pytest.raises(ValueError, match="batch size"):
        wrapper._plan_staged(staging[:2], kv[:2], indices[:1], last[:1], lens[:1], causal=True,
                             dtype=torch.bfloat16)
    assert wrapper.attn_wrapper._max_total_num_rows is None
    staging[:3].copy_(_i32(0, 4, 8))
    wrapper._plan_staged(staging[:3], kv, indices, last, lens, causal=True, dtype=torch.bfloat16)
    assert wrapper.attn_wrapper._max_total_num_rows == 8


def test_a_failed_later_prefill_plan_keeps_the_captured_row_count(amd_prefill):
    """Only a first plan's failure clears the row count: after that the count
    is the captured graph's, and a later plan with more rows, which fails,
    must leave it, or the next plan would set its own and partition the graph
    for another number of rows."""
    wrapper = amd_prefill()
    kv, last, lens, indices = _i32(0, 1, 2), _i32(16, 16), _i32(16, 16), _i32(3, 5)
    wrapper._plan_staged(_i32(0, 4, 8), kv, indices, last, lens, causal=True, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="more rows"):
        wrapper._plan_staged(_i32(0, 8, 16), kv, indices, last, lens, causal=False, dtype=torch.bfloat16)
    assert wrapper.attn_wrapper._max_total_num_rows == 8


@pytest.mark.parametrize("keeps", [False, True])
def test_a_direct_prefill_plan_restates_the_row_count_only_where_its_build_keeps_one(
    amd_prefill, monkeypatch, keeps,
):
    """FlashInfer 0.7.2's plan keeps the step's row count (``_qo_indptr_last``)
    and AMD's build keeps none: the direct path restates it exactly where the
    checked build's entry says its plan keeps it, so checking another build
    and recording that in its entry is all it takes."""
    from mstar.engine.resources.attn import wrappers

    checked = wrappers.DIRECT_PLAN_FLASHINFER_VERSIONS["rocm"]
    monkeypatch.setitem(
        wrappers.DIRECT_PLAN_FLASHINFER_VERSIONS, "rocm", dataclasses.replace(checked, keeps_qo_indptr_last=keeps),
    )
    wrappers._checked_flashinfer.cache_clear()
    wrapper = amd_prefill()
    kv, last, lens, indices = _i32(0, 1, 2), _i32(16, 16), _i32(16, 16), _i32(3, 5)
    for qo in (_i32(0, 16, 32), _i32(0, 3, 5)):
        wrapper._plan_staged(qo, kv, indices, last, lens, causal=True, dtype=torch.bfloat16)
    assert wrapper.attn_wrapper.full_plans == 1, "the second plan should take the direct path"
    assert getattr(wrapper.attn_wrapper, "_qo_indptr_last", None) == (5 if keeps else None)


@pytest.mark.parametrize("rocm", [False, True])
def test_each_platform_plans_directly_on_its_own_flashinfer_only(monkeypatch, caplog, rocm):
    """NVIDIA's release and AMD's build were each checked on their own
    platform only, and an unchecked version's warning names the one to
    install there."""
    from mstar.engine.resources.attn import wrappers

    monkeypatch.setattr(wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: rocm))
    own = wrappers.DIRECT_PLAN_FLASHINFER_VERSIONS["rocm" if rocm else "cuda"]
    try:
        for version, direct in (("0.7.2", not rocm), ("0.6.18+amd.2", rocm), (None, False)):
            monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__=version))
            wrappers._checked_flashinfer.cache_clear()
            caplog.clear()
            assert wrappers._checked_flashinfer() is (own if direct else None), version
            install = "AMD's FlashInfer v0.6.18+amd.2" if rocm else "pip install flashinfer-python==0.7.2"
            assert (install in caplog.text) is not direct, caplog.text
    finally:
        wrappers._checked_flashinfer.cache_clear()


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("rocm", [False, True])
def test_resident_gather_follows_what_was_checked_on_the_build(monkeypatch, rocm, resident):
    """A decode wrapper that plans directly lets a resident step write its
    paged arrays in its graph, and a tensor-core one replays repeats, on a
    build whose entry records resident steps as checked: NVIDIA's release, not
    yet AMD's. Checking them on AMD's build and recording it lifts the gate,
    with nothing else to change."""
    from mstar.engine.resources.attn import wrappers

    platform = "rocm" if rocm else "cuda"
    checked = dataclasses.replace(wrappers.DIRECT_PLAN_FLASHINFER_VERSIONS[platform], resident=resident)
    monkeypatch.setitem(wrappers.DIRECT_PLAN_FLASHINFER_VERSIONS, platform, checked)
    native = Mock(return_value=SimpleNamespace(plan=Mock()))
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        __version__=checked.version, BatchDecodeWithPagedKVCacheWrapper=native,
    ))
    monkeypatch.setattr(wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: rocm))
    wrappers._checked_flashinfer.cache_clear()
    try:
        wrapper = FlashInferDecodeWrapper(
            workspace_buffer=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
            num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16,
            batch_size=2, max_num_pages=4, device=torch.device("cpu"), accelerator_graph=True,
        )
        assert not wrapper.supports_gather_resident, "no plan yet, so no direct path"
        wrapper._direct.arm((torch.bfloat16, -1, torch.int32), ([], (4, 5)))  # what a first plan leaves
        monkeypatch.setattr(wrappers, "_decode_direct_variant", lambda w: wrappers._TENSOR_CORE_DECODE)
        assert wrapper.supports_gather_resident is resident
        assert wrapper.lengths_move, "the one gate is the build's entry, not this kernel property"
        assert wrapper.supports_repeats is resident
    finally:
        wrappers._checked_flashinfer.cache_clear()


class _Decode:
    """FlashInfer's captured decode wrapper as far as the direct path's gates
    go: its full plans counted, the window ``run`` reads kept."""

    def __init__(self, *args, **kwargs):
        self.full_plans, self._window_left = 0, -1

    def plan(self, *, window_left, **kwargs):
        self.full_plans += 1
        self._window_left = window_left


def _direct_decode_wrapper(monkeypatch):
    """A captured decode wrapper whose plans take the direct path wherever its
    gates let them, each direct plan's indptr kept in ``.direct``."""
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(BatchDecodeWithPagedKVCacheWrapper=_Decode))
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: False)
    wrapper = FlashInferDecodeWrapper(
        workspace_buffer=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
        num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16,
        batch_size=2, max_num_pages=4, device=torch.device("cpu"), accelerator_graph=True,
    )
    # what a plan that resolved to the direct path leaves; a windowed one resolves to none
    monkeypatch.setattr(
        wrapper, "_direct_planner", lambda **_: ([], (4, 5)) if wrapper.attn_wrapper._window_left == -1 else None,
    )
    wrapper.direct = []
    monkeypatch.setattr(wrapper, "_plan_direct", lambda indptr, *args: wrapper.direct.append(indptr))
    return wrapper


def test_a_full_decode_plan_drops_the_direct_planner(monkeypatch):
    """A full plan rewrites the state ``run`` reads, such as the window. A
    windowed step plans in full, whatever else the direct path would take, and
    after a full plan the next unwindowed step must plan in full too, not
    restate the plan before it, even when that full plan builds no planner of
    its own (it had no host lengths)."""
    wrapper = _direct_decode_wrapper(monkeypatch)
    w = wrapper.attn_wrapper
    batch = dict(paged_kv_indptr=_i32(0, 1, 2), paged_kv_indices=_i32(3, 1), paged_kv_last_page_len=_i32(1, 1))
    lens = _i32(1, 1)
    wrapper.plan(dtype=torch.bfloat16, kv_lens=lens, **batch)
    wrapper.plan(dtype=torch.bfloat16, kv_lens=lens, **batch)
    assert (w.full_plans, len(wrapper.direct)) == (1, 1)
    wrapper.plan(dtype=torch.bfloat16, kv_lens=lens, window_left=8, **batch)
    assert (w.full_plans, len(wrapper.direct), w._window_left) == (2, 1, 8)
    wrapper.plan(dtype=torch.bfloat16, kv_lens=lens, **batch)
    wrapper.plan(dtype=torch.bfloat16, kv_lens=lens, **batch)
    assert (w.full_plans, len(wrapper.direct)) == (3, 2)
    wrapper.plan(dtype=torch.bfloat16, kv_lens=None, window_left=8, **batch)
    wrapper.plan(dtype=torch.bfloat16, kv_lens=lens, **batch)
    assert (w.full_plans, len(wrapper.direct)) == (5, 2)
    assert w._window_left == -1


def test_a_direct_decode_plan_takes_only_a_host_indptr_of_the_planned_dtype(monkeypatch):
    """The planner reads the indptr by raw pointer on the host, as the index
    type FlashInfer built it for. plan() copies a device indptr to the host and
    builds the planner for its dtype, so any other indptr plans in full."""
    wrapper = _direct_decode_wrapper(monkeypatch)
    indptr = _i32(0, 1, 2)
    batch = dict(paged_kv_indices=_i32(3, 1), paged_kv_last_page_len=_i32(1, 1), kv_lens=_i32(1, 1))
    wrapper.plan(paged_kv_indptr=indptr, dtype=torch.bfloat16, **batch)
    for given, takes_direct in (
        (indptr.long(), False),
        (indptr, False),  # the planner FlashInfer built for the int64 indptr before
        (_OnDevice(indptr), False),
        (indptr, True),
    ):
        wrapper.direct.clear()
        wrapper.plan(paged_kv_indptr=given, dtype=torch.bfloat16, **batch)
        assert bool(wrapper.direct) == takes_direct, (given.dtype, given.device)


def test_a_schedule_only_plan_takes_only_what_the_direct_path_takes(monkeypatch):
    """``plan_schedule`` hands the planner the indptr and lengths as the direct
    path does (the indptr read by raw pointer), so it takes them only as the
    direct path does: on the host, int32 lengths and an indptr of the planned
    type, after a full plan that left the direct path in place."""
    wrapper = _direct_decode_wrapper(monkeypatch)
    indptr, lens = _i32(0, 1, 2), _i32(1, 1)
    batch = dict(paged_kv_indices=_i32(3, 1), paged_kv_last_page_len=_i32(1, 1))
    wrapper.plan(paged_kv_indptr=indptr, dtype=torch.bfloat16, kv_lens=None, window_left=8, **batch)
    with pytest.raises(RuntimeError, match="needs a full plan on the direct path first"):
        wrapper.plan_schedule(indptr, lens)
    wrapper.plan(paged_kv_indptr=indptr, dtype=torch.bfloat16, kv_lens=lens, **batch)
    w = wrapper.attn_wrapper
    wrapper._direct.args, wrapper._direct.slots = [None, None], (0, 1)
    w._paged_kv_indices_buf = torch.zeros(4, dtype=torch.int32)
    w._cached_module = SimpleNamespace(plan=lambda *args: args)
    for given_indptr, given_lens in (
        (indptr.long(), lens), (_OnDevice(indptr), lens), (indptr, lens.long()), (indptr, _OnDevice(lens)),
        (indptr, None),
    ):
        with pytest.raises(ValueError, match="takes host int32 lengths"):
            wrapper.plan_schedule(given_indptr, given_lens)
    wrapper.plan_schedule(indptr, lens)
    assert w._plan_info == (indptr, lens)


def test_the_paged_wrappers_plan_in_one_place_each_way():
    """Every full FlashInfer plan of a paged wrapper goes through
    ``_FlashInferPaged._plan_full``, which drops the direct planner first and
    arms it only off a plan that succeeded, and every direct one through
    ``_DirectPlan.plan``. A full plan anywhere else would leave a direct
    planner restating state it no longer matches."""
    import ast
    import inspect

    from mstar.engine.resources.attn import wrappers

    sites = []
    for cls in ast.parse(inspect.getsource(wrappers)).body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for fn in (f for f in cls.body if isinstance(f, ast.FunctionDef)):
            for node in ast.walk(fn):
                # FlashInfer's plan is read off its wrapper: `attn_wrapper.plan`, or a local alias `w.plan`
                if isinstance(node, ast.Attribute) and node.attr == "plan":
                    owner = ast.unparse(node.value)
                    if owner in ("w", "self._workspace") or owner.endswith(("attn_wrapper", "_cached_module")):
                        sites.append((cls.name, fn.name, owner))
    assert sorted(sites) == [
        ("_DirectPlan", "plan", "w._cached_module"),
        ("_FlashInferPaged", "_plan_full", "self._workspace"),
        ("_FlashInferPaged", "_plan_full", "w"),
    ], sites


@pytest.mark.parametrize("tensor_cores", [True, False])
def test_mixed_wrapper_builds_both_halves_in_graph_mode(monkeypatch, tensor_cores):
    """The mixed-walk wrapper is only ever built for a captured bucket, so a
    keyword its halves do not take fails every mixed capture."""
    decode = Mock(return_value=SimpleNamespace(plan=Mock()))
    prefill = Mock(return_value=SimpleNamespace(plan=Mock()))
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        BatchDecodeWithPagedKVCacheWrapper=decode,
        BatchPrefillWithPagedKVCacheWrapper=prefill,
    ))
    mixed = FlashInferMixedWrapper(
        decode_workspace=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
        prefill_workspace=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
        num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16,
        batch_size=8, max_total_tokens=64, max_num_pages=32, max_prefill_rows=2,
        device=torch.device("cpu"), use_tensor_cores=tensor_cores,
    )

    assert mixed._decode.accelerator_graph and mixed._prefill.accelerator_graph
    assert mixed._decode.batch_size == 8
    # a sink row ahead of the prompt rows and one behind them
    assert mixed._prefill.batch_size == 4
    # the tensor-core decode half is the paged prefill kernel (FA2)
    built = prefill.call_args_list + decode.call_args_list
    assert len(built) == 2 and all(c.kwargs["use_cuda_graph"] for c in built)
    assert decode.call_count == (0 if tensor_cores else 1)
    if tensor_cores:
        assert prefill.call_args_list[0].kwargs["backend"] == "fa2"


@pytest.mark.parametrize(("tp", "sp", "ulysses", "heads"), [
    (1, 1, True, 8), (2, 1, True, 4), (1, 2, True, 4), (2, 2, True, 2), (2, 2, False, 4),
])
def test_cfg_ranks_keep_every_head(tp, sp, ulysses, heads):
    """On a lockstep instance with a two-rank CFG axis, a Ulysses ragged attention's
    heads split over the TP x SP ranks only (any other over TP only): each CFG rank
    runs whole guidance branches, so the instance's world size over-counts the head
    shards."""
    from mstar.distributed.communication import CommGroup, JointGroups
    from mstar.engine.resources import RaggedAttentionConfig, RaggedAttentionSpec
    from mstar.engine.resources.base import EngineResourceInfo, build_resource
    from mstar.engine.resources.sequence_shard import SeqShardSpec

    def group(size):
        return CommGroup(my_global_rank=0, my_group_rank=0, group_members=list(range(size)))

    joint = JointGroups(tp_group=group(tp), sp_group=group(sp), cfg_group=group(2), instance=group(tp * sp * 2))
    spec = RaggedAttentionSpec(
        resource_key="by_hand", nodes={"dit"},
        config=RaggedAttentionConfig(num_qo_heads=8, num_kv_heads=8, head_dim=64),
    )
    # what `RaggedAttentionSpec.derive` sets over a node whose sequence shard splits a label the spec lists
    spec.shard_key, spec.sp_exchange = ("shard", "ulysses") if ulysses else (None, "none")
    mgr = build_resource(spec, EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.bfloat16, joint_comm_group=joint,
        dependencies={"shard": SeqShardSpec("shard", {"dit"}, ("main",), 0)} if ulysses else {},
    ))
    assert mgr._kwargs["num_qo_heads"] == heads


def test_a_dropped_manager_leaves_the_op_registry():
    """The custom op finds a manager by key; the registry must not keep one
    alive past the engine that built it, nor hand one engine's key to
    another's manager over the same resource key."""
    import gc

    from mstar.engine.resources import RaggedAttentionConfig, RaggedAttentionSpec
    from mstar.engine.resources.attn.ragged.base import _MANAGERS
    from mstar.engine.resources.base import EngineResourceInfo, build_resource

    spec = RaggedAttentionSpec(
        resource_key="dropped", nodes={"encoder"},
        config=RaggedAttentionConfig(num_qo_heads=4, num_kv_heads=4, head_dim=64),
    )
    info = EngineResourceInfo(device=torch.device("cpu"), compute_dtype=torch.bfloat16)
    mgr, other = build_resource(spec, info), build_resource(spec, info)
    assert _MANAGERS[mgr._key] is mgr and _MANAGERS[other._key] is other
    key = mgr._key
    del mgr
    gc.collect()
    assert key not in _MANAGERS


def test_a_ragged_wrapper_does_not_replan_an_unchanged_layout(monkeypatch):
    """A denoise loop declares the same segments every step: the wrapper keeps
    its last schedule, so only a changed layout, causal flag or another slot's
    wrapper plans the kernel again."""
    planned = []
    real_plan = DenseRaggedPrefillWrapper._plan_kernel
    monkeypatch.setattr(
        DenseRaggedPrefillWrapper, "_plan_kernel", lambda self, *a: planned.append(self) or real_plan(self, *a),
    )
    manager = DenseRaggedManager(
        torch.device("cpu"), torch.bfloat16, RaggedAttentionConfig(num_qo_heads=2, num_kv_heads=2, head_dim=64), "x",
    )

    def plan(*spans, causal=False, slot=0):
        segments = tuple(Segment(request_id=f"r{i}", label="main", span=n) for i, n in enumerate(spans))
        ctx = StepContext(request_ids=[s.request_id for s in segments], graph_walk="w", slot=slot, capture=False)
        manager.plan(AttentionStep(segments=segments, causal=causal), ctx)

    plan(64, 32)
    plan(64, 32)
    assert len(planned) == 1 and manager.num_segments() == 2
    plan(64, 32, slot=1)
    assert len(planned) == 2 and planned[1] is not planned[0]
    plan(64, 32, causal=True)
    plan(64, 33)
    assert len(planned) == 4


def test_cross_pair_with_both_sides_split_is_refused_at_its_first_split_step():
    # a hand-written spec: only the split step knows both labels split (load checks state-contract reads)
    from mstar.engine.resources.sequence_shard import SeqRange, SeqShardPlan

    manager = object.__new__(FlashInferRaggedCrossManager)
    manager._kv_labels = {}
    group = SimpleNamespace(rank=0)
    plan = SeqShardPlan(True, {"video": SeqRange(group, (8, 8), 2), "text": SeqRange(group, (2, 2), 2)})
    segments = (Segment("r0", "video", 16), Segment("r0", "text", 4))
    step = RaggedCrossAttentionStep(segments=segments, pairs=(("video", "text"),))
    with pytest.raises(ValueError, match="splits both sides"):
        manager._plan_layouts(step, StepContext(request_ids=["r0"], graph_walk="w", slot=0, capture=False), {}, plan)
