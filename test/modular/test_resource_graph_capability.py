
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed import ReduceOp

from mstar.distributed.communication import JointGroups
from mstar.engine.accelerator_graph_config import (
    BatchedAcceleratorGraphConfig,
    PiecewiseBatchedConfig,
    PiecewisePackedConfig,
)
from mstar.engine.accelerator_graph_runner import (
    AcceleratorGraphRunner,
    CaptureCost,
    DropCause,
    PiecewiseAcceleratorGraphRunner,
    PiecewiseGraphKey,
    blocked_capture_resources,
    buckets_without_graphs,
    fail_if_graphs_required,
)
from mstar.model.submodule_base import NodeInputs
from mstar.testing_utils.resource import make_resource


@pytest.mark.parametrize("device_type", ["cpu", "cuda", "xpu"])
def test_resource_owns_kernel_capture_support(device_type):
    from mstar.engine.resources.attn.cross import FlashInferCrossManager
    from mstar.engine.resources.attn.dense import DenseAttentionManager
    from mstar.engine.resources.attn.flashinfer import FlashInferManager
    from mstar.engine.resources.attn.ragged.flashinfer import FlashInferRaggedManager
    from mstar.engine.resources.linear_attn.gdn import GDNManager
    from mstar.engine.resources.linear_attn.mamba2 import Mamba2Manager
    from mstar.engine.resources.sampler.resource import SamplerResource

    if device_type == "cuda":
        for cls in (FlashInferManager, FlashInferRaggedManager,
                    FlashInferCrossManager, GDNManager, Mamba2Manager):
            resource = object.__new__(cls)
            resource._device = torch.device(device_type)
            assert resource.can_capture()
    sampler = object.__new__(SamplerResource)
    sampler._device = torch.device(device_type)
    assert sampler.can_capture() is (device_type != "cpu")
    assert not object.__new__(DenseAttentionManager).can_capture()


@pytest.mark.parametrize("piecewise", [False, True])
@pytest.mark.parametrize("can_capture", [False, True])
def test_resource_capability_filters_recipes_and_preserves_strict_mode(
    monkeypatch, caplog, piecewise, can_capture,
):
    resource = make_resource(can_capture=lambda: can_capture)
    step = SimpleNamespace(steps={"attention": object()}, state={})
    declare = Mock(return_value=step)
    step_runner = Mock()
    if piecewise:
        config = PiecewiseBatchedConfig(
            seq_len=4, capture_batch_sizes=[1, 2], declare_step=declare,
            capture_fn=lambda **kwargs: None, make_static_inputs=lambda shape: {},
        )
        runner = PiecewiseAcceleratorGraphRunner(
            label="blocks", config=config, resources={"attention": resource},
            step_runner=step_runner, device=torch.device("cpu"),
            autocast_dtype=None, num_slots=2,
        )
    else:
        config = BatchedAcceleratorGraphConfig(
            capture_graph_walk="decode", capture_batch_sizes=[1, 2],
            single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
        )
        submodule = SimpleNamespace(
            get_accelerator_graph_configs=lambda *args: [config], declare_step=declare,
            compiled_entries_per_shape=1,
        )
        runner = AcceleratorGraphRunner(
            submodule_name="llm", submodule=submodule, resources={"attention": resource},
            step_runner=step_runner, device=torch.device("cpu"), autocast_dtype=None,
            joint_comm_group=SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
        )

    specs = runner.prepare_for_capture()
    assert bool(specs) is can_capture
    assert runner.prepare_for_capture() is specs
    missing = buckets_without_graphs({}, {"llm": {"blocks": runner}}) if piecewise else (
        buckets_without_graphs({"llm": runner}, {})
    )
    if can_capture:
        step_runner.build_accelerator_graph_buffers.assert_called_once()
        assert not missing
    else:
        step_runner.build_accelerator_graph_buffers.assert_not_called()
        step_runner.ingest_capture_row.assert_not_called()
        assert declare.call_count == 1, "capability is checked once per recipe"
        assert "resources cannot capture: ['attention']" in caplog.text
        assert list(missing.values()) == [DropCause.REFUSED] * 2
        monkeypatch.setenv("MSTAR_REQUIRE_ACCELERATOR_GRAPHS", "1")
        with pytest.raises(RuntimeError, match="accelerator graphs are required"):
            fail_if_graphs_required(missing)


def test_a_config_a_resource_blocks_neither_replays_its_walk_nor_caps_its_batch():
    config = BatchedAcceleratorGraphConfig(
        capture_graph_walk="decode", capture_batch_sizes=[1, 2],
        single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
    )
    submodule = SimpleNamespace(
        get_accelerator_graph_configs=lambda *args: [config], compiled_entries_per_shape=1,
        declare_step=Mock(return_value=SimpleNamespace(steps={"attention": object()}, state={})),
    )
    runner = AcceleratorGraphRunner(
        submodule_name="llm", submodule=submodule, resources={"attention": make_resource(can_capture=lambda: False)},
        step_runner=Mock(), device=torch.device("cpu"), autocast_dtype=None,
        joint_comm_group=SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
    )
    assert runner.max_batch_size_for("decode") == 2 and runner.captures_walk("decode")
    runner.prepare_for_capture()
    assert runner.max_batch_size_for("decode") is None and not runner.captures_walk("decode"), (
        "the scheduler would split an eager walk at a batch size nothing was captured for"
    )


@pytest.mark.parametrize("piecewise", [False, True])
def test_empty_capture_batch_sizes_capture_nothing(piecewise):
    """``capture_batch_sizes=[]`` means no capture in both runners (``None`` is the
    runner's defaults)."""
    resource = SimpleNamespace(can_capture=lambda: True, force_double_buffer=False, lean_capture=False)
    declare = Mock(return_value=SimpleNamespace(steps={"attention": object()}))
    if piecewise:
        runner = PiecewiseAcceleratorGraphRunner(
            label="blocks", config=PiecewiseBatchedConfig(
                seq_len=4, capture_batch_sizes=[], declare_step=declare,
                capture_fn=lambda **kwargs: None, make_static_inputs=lambda shape: {},
            ),
            resources={"attention": resource}, step_runner=Mock(), device=torch.device("cpu"),
            autocast_dtype=None, num_slots=2,
        )
    else:
        config = BatchedAcceleratorGraphConfig(
            capture_graph_walk="decode", capture_batch_sizes=[],
            single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
        )
        runner = AcceleratorGraphRunner(
            submodule_name="llm",
            submodule=SimpleNamespace(
                get_accelerator_graph_configs=lambda *args: [config], declare_step=declare,
                compiled_entries_per_shape=1,
            ),
            resources={"attention": resource}, step_runner=Mock(), device=torch.device("cpu"),
            autocast_dtype=None, joint_comm_group=SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
        )
        assert runner.max_batch_size_for("decode") is None and runner.max_capture_bs({"decode"}) == 0
    assert not runner.prepare_for_capture()
    declare.assert_not_called()


def test_a_resource_that_overrides_can_capture_alone_still_blocks_each_step():
    """A resource written before `can_capture_step` answers for every step through `can_capture`."""
    step = SimpleNamespace(steps={"attention": object()})
    blocked = blocked_capture_resources(step, {"attention": make_resource(can_capture=lambda: False)})
    assert blocked == ["attention"], "an override of can_capture alone no longer reaches the runner"


def _region(batch_sizes: list[int], can_capture: bool = True, **kwargs) -> PiecewiseAcceleratorGraphRunner:
    return PiecewiseAcceleratorGraphRunner(
        label="blocks", config=PiecewiseBatchedConfig(
            seq_len=4, capture_batch_sizes=batch_sizes,
            declare_step=Mock(return_value=SimpleNamespace(steps={"attention": object()}, state={})),
            capture_fn=lambda **kwargs: None, make_static_inputs=lambda shape: {},
        ),
        resources={"attention": make_resource(can_capture=lambda: can_capture)}, step_runner=Mock(),
        device=torch.device("cpu"), autocast_dtype=None, num_slots=1, **kwargs,
    )


@pytest.mark.parametrize("refused", [False, True])
@pytest.mark.parametrize("piecewise", [False, True])
def test_no_graph_backend_leaves_every_requested_bucket_without_a_graph(monkeypatch, piecewise, refused):
    """A device with no graph backend captures nothing, so under
    MSTAR_REQUIRE_ACCELERATOR_GRAPHS every bucket a node asked for fails
    startup, not an empty list: the plain buckets, as a lean twin's steps
    would replay its plain bucket. One a resource refused keeps that cause,
    which fails a required region's startup (no graph backend alone doesn't)."""
    if piecewise:
        runner = _region([1, 2], can_capture=not refused)
    else:
        config = BatchedAcceleratorGraphConfig(
            capture_graph_walk="decode", capture_batch_sizes=[1, 2],
            single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
        )
        step = SimpleNamespace(steps={"attention": object(), "sampler": object()}, state={})
        runner = AcceleratorGraphRunner(
            submodule_name="llm",
            submodule=SimpleNamespace(
                get_accelerator_graph_configs=lambda *args: [config], compiled_entries_per_shape=1,
                declare_step=Mock(return_value=step),
            ),
            resources={
                "attention": make_resource(can_capture=lambda: not refused),
                "sampler": make_resource(can_capture=lambda: True, lean_capture=True),
            },
            step_runner=Mock(), device=torch.device("cpu"), autocast_dtype=None,
            joint_comm_group=SimpleNamespace(world_size=1), num_slots=2, head_shards=1,
        )
    assert runner._graph_backend is None
    specs = runner.prepare_for_capture()
    if refused:
        assert not specs, "the refused config leaves nothing to capture"
    else:
        assert piecewise or any(spec.bucket.lean for spec in specs), "a lean twin beside each plain bucket"
    runner.warmup_and_capture(None)
    regions = {"llm": {"blocks": runner}} if piecewise else {}
    missing = buckets_without_graphs({} if piecewise else {"llm": runner}, regions)
    assert list(missing.values()) == [DropCause.REFUSED if refused else DropCause.NO_BACKEND] * 2
    monkeypatch.setenv("MSTAR_REQUIRE_ACCELERATOR_GRAPHS", "1")
    with pytest.raises(RuntimeError, match="but 2 requested buckets have no graph on this worker"):
        fail_if_graphs_required(missing)


def test_a_batch_size_listed_twice_is_one_bucket_without_a_graph(monkeypatch):
    """``capture_batch_sizes=[1, 1]`` (Kokoro takes it) is one shape: the plan
    leaving it out drops it once, and the strict check counts one bucket."""
    backend = SimpleNamespace(is_available=lambda: True, set_device=lambda: None, graph_pool_handle=lambda: None)
    runner = _region([1, 1], device_capability=SimpleNamespace(graph_backend=backend))
    assert [(shape.bs, shape.total_tokens) for shape in runner.prepare_for_capture()] == [(1, 4)]
    runner.warmup_and_capture(set())  # a plan that kept none of it
    assert runner.dropped_shapes == {(1, 4): DropCause.UNPLANNED}
    monkeypatch.setenv("MSTAR_REQUIRE_ACCELERATOR_GRAPHS", "1")
    with pytest.raises(RuntimeError, match=r"but 1 requested bucket has no graph on this worker: "
                                           r"left out of the capture plan: llm blocks bs=1 total_tokens=4$"):
        fail_if_graphs_required(buckets_without_graphs({}, {"llm": {"blocks": runner}}))


class _Peer:
    """The other rank of two, with its flags for each agreement in turn: the plan's, the costs', the captures'."""

    world_size = 2

    def __init__(self, *flags: list[int]):
        self._flags = list(flags)

    def barrier(self):
        pass

    def agree(self, values, op):
        pick = min if op == ReduceOp.MIN else max
        return [int(pick(a, b)) for a, b in zip(values, self._flags.pop(0), strict=True)]


# flags in capture order, (2, 8) then (1, 4); the (2, 8) shape is the one dropped
@pytest.mark.parametrize(("unplanned", "fails", "peer_plan", "peer_capture", "cause"), [
    (True, False, [1, 1], [1, 1], DropCause.UNPLANNED),
    (False, False, [0, 1], [0, 1], DropCause.PEER),
    (False, False, [1, 1], [0, 1], DropCause.PEER),
    (False, True, [1, 1], [1, 1], DropCause.FAILED),
    (False, True, [1, 1], [0, 1], DropCause.FAILED),
], ids=["unplanned_here", "peer_left_it_out", "peer_failed", "failed_here", "failed_on_both"])
def test_a_regions_dropped_shape_records_why_where_it_is_dropped(unplanned, fails, peer_plan, peer_capture, cause):
    """As a full runner's bucket: a peer's plan or capture drops a shape here
    too, which is the peer's doing; a failure here is this rank's own."""
    backend = SimpleNamespace(is_available=lambda: True, set_device=lambda: None, graph_pool_handle=lambda: None)
    peer = _Peer(peer_plan, [1, 1], peer_capture)
    runner = _region(
        [1, 2], device_capability=SimpleNamespace(graph_backend=backend),
        joint_comm_group=JointGroups(tp_group=peer, sp_group=peer, instance=peer),
    )
    shapes = runner.prepare_for_capture()
    runner._capture_costs = {runner._bucket(shape): CaptureCost(0, 0, 0, 1) for shape in shapes}

    def capture(shape, slot, forwards):
        if fails and shape.bs == 2:
            raise RuntimeError("out of memory")
        runner._graphs[PiecewiseGraphKey(bs=shape.bs, seq_len=shape.total_tokens, slot=slot)] = object()

    runner._capture_one = capture
    runner.warmup_and_capture({runner._bucket(shape) for shape in shapes if shape.bs == 1 or not unplanned})

    assert runner.dropped_shapes == {(2, 8): cause}
    assert [key.bs for key in runner._graphs] == [1]


@pytest.mark.parametrize("packed", [False, True])
def test_a_regions_error_says_where_a_dropped_shapes_steps_run(caplog, packed):
    """The ERROR line says what ``_resolve`` does with a dropped shape's step. A
    batched region looks up only its padded batch size's graph, so the step
    runs eagerly beside a larger batch size's graph; a packed one takes the
    smallest captured token bucket of that batch size it fits."""
    backend = SimpleNamespace(is_available=lambda: True, set_device=lambda: None, graph_pool_handle=lambda: None)
    step = dict(
        declare_step=Mock(return_value=SimpleNamespace(steps={"attention": object()}, state={})),
        capture_fn=lambda **kwargs: None, make_static_inputs=lambda shape: {},
    )
    config = (
        PiecewisePackedConfig(total_tokens=[4, 8], capture_batch_sizes=[1], **step) if packed
        else PiecewiseBatchedConfig(seq_len=4, capture_batch_sizes=[1, 2], **step)
    )
    runner = PiecewiseAcceleratorGraphRunner(
        label="blocks", config=config, resources={"attention": make_resource(can_capture=lambda: True)},
        step_runner=Mock(), device=torch.device("cpu"), autocast_dtype=None, num_slots=1,
        device_capability=SimpleNamespace(graph_backend=backend),
    )
    runner.prepare_for_capture()
    with caplog.at_level(logging.ERROR):
        runner.warmup_and_capture(set())  # a plan that kept none of it
    where = "eagerly or on a larger token bucket's graph" if packed else "eagerly"
    assert f"these have no graph, their steps run {where}: left out of the capture plan: bs=" in caplog.text
    # the larger shape's graph after all: a step of the (1, 4) shape replays it only when packed
    bs, tokens = (1, 8) if packed else (2, 8)
    runner._graphs[PiecewiseGraphKey(bs=bs, seq_len=tokens, slot=0)] = graph = object()
    assert runner._resolve(1, 4) is (graph if packed else None)


def test_a_resource_can_block_one_kind_of_step_and_not_another():
    kda = make_resource(can_capture_step=lambda step: step == "decode")
    assert blocked_capture_resources(SimpleNamespace(steps={"kda": "prefill"}), {"kda": kda}) == ["kda"]
    assert blocked_capture_resources(SimpleNamespace(steps={"kda": "decode"}), {"kda": kda}) == [], (
        "the step's own answer should decide, not can_capture's"
    )
