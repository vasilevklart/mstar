
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mstar.engine.accelerator_graph_config import (
    BatchedAcceleratorGraphConfig,
    PiecewiseBatchedConfig,
)
from mstar.engine.accelerator_graph_runner import (
    LEFT_OUT_OF_PLAN,
    AcceleratorGraphRunner,
    PiecewiseAcceleratorGraphRunner,
    blocked_capture_resources,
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
    if can_capture:
        step_runner.build_accelerator_graph_buffers.assert_called_once()
        missing = runner.dropped_shapes if piecewise else runner.dropped_buckets
        assert not missing
    else:
        step_runner.build_accelerator_graph_buffers.assert_not_called()
        step_runner.ingest_capture_row.assert_not_called()
        assert declare.call_count == 1, "capability is checked once per recipe"
        assert "resources cannot capture: ['attention']" in caplog.text
        missing = runner.dropped_shapes if piecewise else runner.dropped_buckets
        assert len(missing) == 2
        # dropped by design, and said why: nothing failed to capture
        refused = runner.refused_shapes if piecewise else runner.refused_buckets
        assert set(refused) == set(missing)
        assert set(refused.values()) == {"resource attention can't run its step in a graph"}
        monkeypatch.setenv("MSTAR_REQUIRE_ACCELERATOR_GRAPHS", "1")
        with pytest.raises(RuntimeError, match="Accelerator graphs are required") as raised:
            fail_if_graphs_required([], {str(bucket): reason for bucket, reason in refused.items()})
        message = str(raised.value)
        assert "0 failed to capture, 2 skipped" in message
        assert "Skipped (resource attention can't run its step in a graph)" in message


def test_the_engine_tells_skipped_buckets_from_failed_captures(monkeypatch):
    """With graphs required, the engine's startup error gives each bucket a
    resource refused, or the capture plan left out, with its reason, and
    only the others as failed captures."""
    from mstar.engine import engine as engine_mod
    from mstar.testing_utils.engine import make_engine, make_mgmt

    attn = "resource attention can't run its step in a graph"

    class _Runner:
        any_graphs = True
        recompile_limit = None
        dropped_buckets = ["decode[bs=1,tokens=1]", "prefill[bs=1,tokens=2048]", "decode[bs=64,tokens=64]"]
        refused_buckets = {"prefill[bs=1,tokens=2048]": attn}
        unplanned_buckets = {"decode[bs=64,tokens=64]"}

        def __init__(self, **kwargs):
            pass

        def prepare_for_capture(self):
            pass

        def warmup_and_capture(self, planned):
            pass

    class _Region(_Runner):
        eager_fallback = False
        required = False
        dropped_shapes = [(4, 512), (4, 1024)]
        refused_shapes = {(4, 1024): attn}
        unplanned_shapes = set()

    mgmt = make_mgmt(SimpleNamespace(warmup_compiles=lambda: None, resident_walks=frozenset))
    mgmt._slots.num_slots = 2
    engine = make_engine(_resources={}, _submodules={"LLM": mgmt})
    monkeypatch.setattr(engine_mod, "AcceleratorGraphRunner", _Runner)
    for name, value in {
        "_compile_regions": lambda: None, "_plan_captures": lambda *args: None,
        "_compile_submodules": lambda limits: None,
        "_build_piecewise_runners": lambda *args: {"attn": _Region()},
    }.items():
        monkeypatch.setattr(engine, name, value, raising=False)
    monkeypatch.setenv("MSTAR_REQUIRE_ACCELERATOR_GRAPHS", "1")
    with pytest.raises(RuntimeError) as raised:
        engine.warmup()
    message = str(raised.value)
    assert "5 buckets would run eagerly: 2 failed to capture, 3 skipped" in message
    assert "Failed to capture: LLM decode[bs=1,tokens=1], LLM attn bs=4 total_tokens=512." in message
    assert f"Skipped ({attn}): LLM prefill[bs=1,tokens=2048], LLM attn bs=4 total_tokens=1024." in message
    assert f"Skipped ({LEFT_OUT_OF_PLAN}): LLM decode[bs=64,tokens=64]." in message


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


def test_a_resource_can_block_one_kind_of_step_and_not_another():
    kda = make_resource(can_capture_step=lambda step: step == "decode")
    assert blocked_capture_resources(SimpleNamespace(steps={"kda": "prefill"}), {"kda": kda}) == ["kda"]
    assert blocked_capture_resources(SimpleNamespace(steps={"kda": "decode"}), {"kda": kda}) == [], (
        "the step's own answer should decide, not can_capture's"
    )
