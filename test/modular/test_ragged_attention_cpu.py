"""Ragged attention checks that need no GPU: head-dimension padding and the
custom op's manager registry."""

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


class _AmdFa2Prefill:
    """AMD's FlashInfer build's paged prefill wrapper as far as a captured fa2
    plan goes: its first plan keeps the row count as a view of the qo_indptr it
    was given, and its planner is recorded."""

    def __init__(self, workspace, layout, *, qo_indptr_buf, paged_kv_indptr_buf, paged_kv_indices_buf,
                 paged_kv_last_page_len_buf, use_cuda_graph, backend):
        self._float_workspace_buffer = workspace
        self._int_workspace_buffer = self._pin_memory_int_workspace_buffer = None
        self._qo_indptr_buf, self._paged_kv_indptr_buf = qo_indptr_buf, paged_kv_indptr_buf
        self._paged_kv_indices_buf, self._paged_kv_last_page_len_buf = paged_kv_indices_buf, paged_kv_last_page_len_buf
        self.is_cuda_graph_enabled, self._backend, self._fixed_batch_size = use_cuda_graph, "fa2", 2
        self._jit_module = self._custom_mask_buf = self._prefix_len_ptr = self._max_total_num_rows = None
        self._window_left, self._logits_soft_cap, self._pos_encoding_mode = -1, 0.0, "NONE"
        self.planned_rows: list[int] = []
        self._cached_module = SimpleNamespace(plan=lambda *args: self.planned_rows.append(int(args[6])) or [0])

    def plan(self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, *, q_data_type, **kwargs):
        self._cached_kv_data_type = q_data_type
        if self._max_total_num_rows is None:
            self._max_total_num_rows = qo_indptr.to("cpu")[-1]
        self._cached_module.plan(None, None, None, qo_indptr, paged_kv_indptr, None, self._max_total_num_rows)


def test_a_direct_prefill_plan_keeps_the_captured_row_count(monkeypatch):
    """A captured wrapper's later plans are partitioned for the rows it was
    captured with. AMD's build keeps that count as a view of the qo_indptr its
    first plan was given, here the staging buffer every plan rewrites: the
    direct planner must take the count, not the view, or a shorter step is
    planned for its own rows (wrong output, as 266d7c9df6 found on ROCm)."""
    from mstar.engine.resources.attn import wrappers

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        __version__="0.6.18+amd.2", BatchPrefillWithPagedKVCacheWrapper=_AmdFa2Prefill,
    ))
    monkeypatch.setattr(wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: True))
    wrappers._direct_plan_supported.cache_clear()
    try:
        wrapper = FlashInferPrefillWrapper(
            workspace_buffer=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
            num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16, batch_size=2,
            max_total_tokens=32, max_num_pages=8, device=torch.device("cpu"), accelerator_graph=True,
        )
        i32 = lambda *x: torch.tensor(x, dtype=torch.int32)  # noqa: E731
        # the staging buffers, rewritten in place for each plan, as `_stage_pinned` does
        qo, kv, last, lens, indices = i32(0, 16, 32), i32(0, 1, 2), i32(16, 16), i32(16, 16), i32(3, 5)
        for step_qo in ((0, 16, 32), (0, 3, 5)):
            qo.copy_(i32(*step_qo))
            wrapper._plan_staged(qo, kv, indices, last, lens, causal=True, dtype=torch.bfloat16)
        assert wrapper._planner_args is not None, "the second plan should take the direct path"
        assert wrapper.attn_wrapper.planned_rows == [32, 32], "every plan is for the captured rows"
    finally:
        wrappers._direct_plan_supported.cache_clear()


@pytest.mark.parametrize("rocm", [False, True])
def test_each_platform_plans_directly_on_its_own_flashinfer_only(monkeypatch, caplog, rocm):
    """NVIDIA's release and AMD's build were each checked on their own
    platform only, and an unchecked version's warning names the one to
    install there."""
    from mstar.engine.resources.attn import wrappers

    monkeypatch.setattr(wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: rocm))
    try:
        for version, direct in (("0.7.2", not rocm), ("0.6.18+amd.2", rocm), (None, False)):
            monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__=version))
            wrappers._direct_plan_supported.cache_clear()
            caplog.clear()
            assert wrappers._direct_plan_supported() is direct, version
            install = "AMD's FlashInfer v0.6.18+amd.2" if rocm else "pip install flashinfer-python==0.7.2"
            assert (install in caplog.text) is not direct, caplog.text
    finally:
        wrappers._direct_plan_supported.cache_clear()


@pytest.mark.parametrize("rocm", [False, True])
def test_a_direct_decode_plan_leaves_resident_gather_off_on_rocm(monkeypatch, rocm):
    """A decode wrapper that plans directly lets a resident step write its
    paged arrays in its graph, and a tensor-core one replays repeats. AMD's
    build plans directly too, but neither is checked on ROCm, so both stay
    off there, as before it planned directly."""
    from mstar.engine.resources.attn import wrappers

    native = Mock(return_value=SimpleNamespace(plan=Mock()))
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(BatchDecodeWithPagedKVCacheWrapper=native))
    wrapper = FlashInferDecodeWrapper(
        workspace_buffer=Workspace(torch.empty(8, dtype=torch.uint8), "test"),
        num_qo_heads=2, num_kv_heads=2, head_dim=64, page_size=16,
        batch_size=2, max_num_pages=4, device=torch.device("cpu"), accelerator_graph=True,
    )
    wrapper._planner_args = []  # what a first plan leaves on the direct path
    monkeypatch.setattr(wrappers, "_decode_direct_variant", lambda w: wrappers._TENSOR_CORE_DECODE)
    monkeypatch.setattr(wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: rocm))
    assert wrapper.supports_gather_resident is not rocm
    assert wrapper.lengths_move, "ROCm's one gate is supports_gather_resident's, not this kernel property's"
    assert wrapper.supports_repeats is not rocm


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
