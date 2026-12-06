"""What a verify step's settle can't serve is refused, and a piecewise region leaves the verify step it runs in alone.

A rewound array's verify counts sit on a host table until the next admit moves the streams back by them, so its pool
publishes each row's length as the step wrote it until then, and `KVManager.correct_len` moves no grouped stream. A
region's step runs inside the node's open step, which settles and commits its own block once.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
import yaml
from test_state_declaration_checks import _StubModel
from test_state_verify import (
    DIM,
    HEADS,
    LAYERS,
    SPAN,
    _array,
    _handle,
    _holed,
    _keeps_blocks,
    _Recurrence,
    _step,
    _StubKV,
    _value_handle,
    _value_step,
)

from mstar.distributed.base import ShardingConfig
from mstar.engine.resources import Segment, StepContext
from mstar.engine.resources.step import PIECEWISE_WALK, BucketKey, SlotLease, SubmoduleStep
from mstar.engine.state import ArrayStep, settle
from mstar.graph.base import GraphEdge, GraphNode
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.testing_utils.model import StubModel
from mstar.validation import DeploymentError, placement, validate_deployment


def _graph(ranks, *walks, nodes=("LLM",)):
    return SimpleNamespace(section=SimpleNamespace(get_nodes=lambda: dict.fromkeys(nodes)), ranks=list(ranks),
                           graph_walks=set(walks))


def _apart(model, graphs) -> list[str]:
    return list(placement._rewound_walks_apart(model, graphs))


class _Verifying(StubModel):
    """Node `llm` prefills and decodes, verifying over a paged pool."""

    def get_graph_walk_graphs(self):
        return {walk: GraphNode(name="llm", input_names=["x"], outputs=[
            GraphEdge(next_node=EMIT_TO_CLIENT, name="y", output_modality="text"),
        ]) for walk in ("prefill", "decode")}

    def get_default_sharding_config(self):
        return ShardingConfig(groups=[], tp_enabled_nodes=set(), shard_dim={})

    def declare_state(self):
        return [_array(nodes={"llm"})]


def test_startup_refuses_a_rewound_node_s_walks_on_other_ranks(tmp_path):
    config = {"max_seq_len": 64, "node_groups": [
        {"node_names": ["llm"], "ranks": [0], "graph_walks": ["prefill"]},
        {"node_names": ["llm"], "ranks": [1], "graph_walks": ["decode"]},
    ]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(DeploymentError) as refused:
        validate_deployment(_Verifying(), config, str(path))
    assert any(problem.startswith("Array 'kv'.verify_span: 4 on node 'llm'") for problem in refused.value.problems)


def test_a_rewound_node_s_walks_on_other_ranks_are_refused():
    graphs = [_graph([2, 3], "decode"), _graph([0, 1], "prefill"), _graph([2, 3], "verify")]
    problems = _apart(_StubModel(_array()), graphs)
    assert len(problems) == 1
    assert ("Array 'kv'.verify_span: 4 on node 'LLM', whose walks ['prefill'] on ranks [0, 1]; walks ['decode', "
            "'verify'] on ranks [2, 3]") in problems[0]


@pytest.mark.parametrize("graphs", [
    [_graph([0, 1], "prefill"), _graph([0, 1], "decode")],
    [_graph([0, 1], "prefill", "decode"), _graph([2, 3], "encode", nodes=("vision",))],
], ids=["one-rank-set", "another-node-apart"])
def test_a_rewound_node_s_walks_on_one_rank_set_pass(graphs):
    assert _apart(_StubModel(_array()), graphs) == []


@pytest.mark.parametrize("array", [_array(span=1), _holed()], ids=["no-verify", "holes"])
def test_walks_apart_pass_where_no_verify_step_rewinds_the_pool(array):
    # a holed pool publishes only what each row kept
    graphs = [_graph([0], "prefill"), _graph([1], "decode")]
    assert _apart(_StubModel(array), graphs) == []


class _GroupedKV(_StubKV):
    config = SimpleNamespace(groups=(None, None))


def test_a_rewound_pool_grouped_by_an_attention_beside_the_contract_is_refused_at_load():
    # a sliding-window AttentionSpec the node declares itself groups the pool where `Rewind.check` can't see it
    with pytest.raises(ValueError, match="verify_span 4 over pool 'kv', which keeps 2 KV groups, and "
                                         "`KVManager.correct_len` moves no grouped stream"):
        _handle(kv=_GroupedKV())


# Piecewise regions inside a verify step


def _region(h, spans=(SPAN, SPAN), capture=False, leased=False, **declared) -> SubmoduleStep:
    """A piecewise region's step over the verify step's rows, as `PiecewiseAcceleratorGraphRunner._declare` makes it."""
    rows = tuple(range(1, len(spans) + 1))
    step = SubmoduleStep(segments=[Segment(row, "main", span) for row, span in zip(rows, spans, strict=True)],
                         state={h.name: ArrayStep(**declared)})
    lease = SlotLease(slot=0, bucket=BucketKey("region", len(rows), sum(spans))) if leased else None
    step.set_ctx(StepContext(request_ids=rows, graph_walk=PIECEWISE_WALK, slot=0, capture=capture, slot_lease=lease))
    return step


def _added(h, tokens):
    k = torch.randn(tokens, HEADS, DIM)
    for layer in range(LAYERS):
        h.add(layer, k=k, v=k)


def test_an_eager_region_leaves_the_open_verify_step_s_run_to_it(monkeypatch):
    # a Value's handle answers for a region's own step while it runs (`begin_region`), which began the verify run as
    # that step's, one that doesn't verify, so the open step's settle found nothing to settle
    binding = _keeps_blocks(monkeypatch)
    h, run = _value_handle()
    step = _value_step(h)
    h.begin_step(step)
    for layer in (0, 1):
        h._update(_Recurrence, layer)
    region = _region(h, spans=(0,))
    h.begin_region(region)
    h.end_region(region, ran=True)
    kept = torch.tensor([2])
    settle(h, kept)
    h.check_step(step)
    assert binding.settled == [(run, kept, "main")], "the open step settles its own block"


def test_a_region_s_replay_leaves_the_open_verify_step_s_commit_to_it():
    # its commit committed the open step's counts, and the open step's own commit did again
    kv = _StubKV()
    h = _handle(kv=kv)
    step = _step(h)
    h.begin_step(step)
    _added(h, 2 * SPAN)
    settle(h, torch.tensor([2, 3]))
    h.commit_step(_region(h, spans=(0, 0), leased=True))
    h.check_step(step)
    h.commit_step(step)
    h.end_step(step)
    assert [rid for rid, _, _ in kv.deferred] == [1, 2], "one correction for the step's rows"


@pytest.mark.parametrize("capture", [False, True], ids=["eager", "capture"])
def test_a_region_s_step_that_verifies_is_refused(capture):
    # captured, its settle would write a count table of the region's slot, which no step's commit reads
    h = _handle()
    with pytest.raises(ValueError, match=r"Array 'kv': a piecewise region's step verifies, and a region runs inside "
                                         r"the node's step"):
        h.begin_step(_region(h, capture=capture, verify=True))
