"""A staged pre-plan promotes only into the step it was planned for.

The plan thread pre-plans the speculated next step of a node while the current
one runs; if the scheduler then dispatches a *different* batch first (a new
request's prefill while a decode step sits pre-planned), that batch must plan
inline and the staged plan must be dropped — not served the other step's
pages (KV) or dereferenced against a lease it does not hold (sampler).
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from test_recurrent_prefix_snapshots import PAGE, A, _pool, _snapshot

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.engine import ExecutingBatch
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.recurrent.config import (
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.step import AdmitOutcome, AllocationFailed, BucketKey, Segment, StepContext
from mstar.model.submodule_base import ARNodeInputs, ARNodeSubmodule
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.worker import make_tp_ranks

PS = 8


def _manager() -> KVManager:
    cfg = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=64 * PS, max_num_pages=64, page_size=PS)
    return KVManager(
        cfg=cfg, name="kv", joint_comm_group=None,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
        device=torch.device("cpu"), dtype=torch.float32,
    )


def _ctx(*rids: str, preplan: bool = False) -> StepContext:
    return StepContext(request_ids=tuple(rids), graph_walk="walk", slot=0, capture=False, is_preplan=preplan)


def _grow(m: KVManager, rid: str, span: int) -> None:
    step = KVStep(segments=(Segment(rid, "main", span),), commit=True)
    ctx = _ctx(rid)
    assert m.admit(step, ctx).ok
    m.plan(step, ctx)
    m.commit(step, ctx)


def test_kv_preplan_promotes_only_into_its_own_step() -> None:
    m = _manager()
    for rid in ("a", "b"):
        m.ingest_request(rid)
    _grow(m, "a", 2 * PS)

    # Stage a's next (decode) step ahead.
    step_a = KVStep(segments=(Segment("a", "main", 1),), commit=True)
    ctx_a = _ctx("a", preplan=True)
    assert m.admit(step_a, ctx_a).ok
    staged = m.plan(step_a, ctx_a)
    assert m._preplanned and staged["main"].views[0].request_id == "a"

    # A different batch (b's prefill) reaches the GPU thread first: it is
    # planned inline, on its own pages, and the staged plan is dropped.
    step_b = KVStep(segments=(Segment("b", "main", 3 * PS),), commit=True)
    ctx_b = _ctx("b")
    assert m.admit(step_b, ctx_b).ok
    out_b = m.plan(step_b, ctx_b)
    assert not m._preplanned
    (view,) = out_b["main"].views
    assert view.request_id == "b" and view.to_compute == 3 * PS
    m.commit(step_b, ctx_b)
    assert m._streams["b"]["main"].stored_len == 3 * PS

    # a's step then plans inline like any un-staged step and commits its token.
    assert m.admit(step_a, _ctx("a")).ok
    out_a = m.plan(step_a, _ctx("a"))
    assert out_a["main"].views[0].request_id == "a"
    m.commit(step_a, _ctx("a"))
    assert m._streams["a"]["main"].stored_len == 2 * PS + 1


def test_kv_preplan_still_promotes_for_its_own_step() -> None:
    m = _manager()
    m.ingest_request("a")
    _grow(m, "a", PS)
    step = KVStep(segments=(Segment("a", "main", 1),), commit=True)
    assert m.admit(step, _ctx("a", preplan=True)).ok
    staged = m.plan(step, _ctx("a", preplan=True))
    promoted = m.plan(step, _ctx("a"))
    assert promoted is staged and not m._preplanned
    m.commit(step, _ctx("a"))
    assert m._streams["a"]["main"].stored_len == PS + 1


# ── runner-level: the stage is all-or-nothing across resources ──────────────
#
# The attention wrappers and the position manager promote whatever is staged
# when their `plan` is next called; they plan against the KV plan output, so
# a KV manager that drops its stage for a foreign step while they promote
# theirs would attend with wrappers laid out for another step's rows
# (observed on H100 as FlashInfer's "q implies q_len_per_req=5 but plan()
# used 1" once five decode rows followed a one-row pre-plan). The runner sees
# the whole step, so it drops the stage on every resource before a foreign
# step admits or plans.

from mstar.engine.resources.runner import StepRunner  # noqa: E402
from mstar.engine.resources.step import ResourceStep, SlotLease, SubmoduleStep  # noqa: E402
from mstar.testing_utils.resource import StubResource  # noqa: E402


class _Blind(StubResource):
    """Promotes a staged pre-plan into whichever step calls `plan` next."""

    def __init__(self, deps: tuple[str, ...] = ()):
        self._deps = set(deps)
        self._preplanned = False
        self.events: list[str] = []

    def depends_on(self):
        return set(self._deps)

    @property
    def supports_preplan(self):
        return True

    def plan(self, step, ctx):
        if self._preplanned:
            self._preplanned = False
            self.events.append("promote")
            return "staged"
        self._preplanned = ctx.is_preplan
        self.events.append("pre_plan" if ctx.is_preplan else "plan")
        return "fresh"

    def clear_preplan(self):
        self._preplanned = False
        self.events.append("clear")


def _step(*rids: str, span: int = 1, slot: int | None = 1, preplan: bool = False) -> SubmoduleStep:
    step = SubmoduleStep(
        steps={"kv": ResourceStep(), "attn": ResourceStep()},
        segments=[Segment(rid, "main", span) for rid in rids],
    )
    lease = None if slot is None else SlotLease(slot=slot, bucket=None)
    step.set_ctx(StepContext(
        request_ids=tuple(rids), graph_walk="decode", slot=slot or 0, capture=False,
        is_preplan=preplan, slot_lease=lease,
    ))
    return step


def _runner() -> tuple[StepRunner, _Blind, _Blind]:
    kv, attn = _Blind(), _Blind(deps=("kv",))
    return StepRunner({"kv": kv, "attn": attn}), kv, attn


def test_runner_drops_the_stage_on_every_resource_for_a_foreign_step(caplog) -> None:
    runner, kv, attn = _runner()
    staged = _step("a", preplan=True)
    assert runner.pre_admit(staged).ok
    runner.pre_plan(staged)
    assert runner.staged
    assert kv.events == ["pre_plan"] and attn.events == ["pre_plan"]

    # b's prefill (more rows, no lease) reaches the GPU thread first: both
    # resources drop the stage and plan b afresh — the blind promoter included.
    # Not the normal path, so it is said out loud, naming both steps.
    foreign = _step("b", span=17, slot=None)
    with caplog.at_level(logging.WARNING, logger="mstar.engine.resources.runner"):
        assert runner.admit(foreign).ok
    assert "dropping the staged pre-plan (walk decode, 1 rows)" in caplog.text
    assert not runner.staged
    out = runner.plan(foreign)
    assert out == {"kv": "fresh", "attn": "fresh"}
    assert kv.events == ["pre_plan", "clear", "plan"]
    assert attn.events == ["pre_plan", "clear", "plan"]

    # a's own step then plans inline like any un-staged step.
    assert runner.plan(_step("a")) == {"kv": "fresh", "attn": "fresh"}
    assert attn.events[-1] == "plan"


def test_runner_promotes_the_stage_into_its_own_step_only() -> None:
    runner, kv, attn = _runner()
    runner.pre_plan(_step("a", "b", preplan=True))
    assert runner.plan(_step("a", "b")) == {"kv": "staged", "attn": "staged"}
    assert kv.events == ["pre_plan", "promote"] and attn.events == ["pre_plan", "promote"]
    # consumed: nothing stays staged for the next step to pick up
    assert runner.plan(_step("a", "b")) == {"kv": "fresh", "attn": "fresh"}

    # the same rows re-declared without their lease are a different step
    runner.pre_plan(_step("a", "b", preplan=True))
    assert runner.plan(_step("a", "b", slot=None)) == {"kv": "fresh", "attn": "fresh"}
    assert attn.events[-2:] == ["clear", "plan"]

    # and so are the same rows on another slot, or with another span
    runner.pre_plan(_step("a", "b", preplan=True))
    assert runner.plan(_step("a", "b", slot=2)) == {"kv": "fresh", "attn": "fresh"}
    runner.pre_plan(_step("a", "b", preplan=True))
    assert runner.plan(_step("a", "b", span=4)) == {"kv": "fresh", "attn": "fresh"}


class _Decoder(ARNodeSubmodule):
    """Runs nothing: each row takes a step of one token over a recurrent state."""

    def prepare_inputs(self, **kwargs):
        return ARNodeInputs(input_seq_len=1)

    def can_batch(self, batch, model_inputs):
        return True

    def step_is_input_free(self, graph_walk):
        return True

    def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
        return SubmoduleStep(
            steps={"state": RecurrentStep(), "later": ResourceStep()},
            segments=[Segment(rid, "main", 1) for rid in request_ids],
        )

    def preprocess(self, graph_walk, engine_inputs, inputs):
        raise AssertionError("no rank gets past its plan")

    forward = preprocess


def _rank_with_a_state(state=None, bucket=BucketKey("decode", 1, 1)):
    """The engine of a rank over a real recurrent state, and a resource after it. Its steps replay the graph captured
    for ``bucket``, so they can be planned ahead, or none."""
    state = state or RecurrentStatePool.build(
        RecurrentStateSpec("state", {"llm"}, RecurrentStateConfig(
            num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(2,), dtype=torch.float32)}, max_slots=5,
        )),
        EngineResourceInfo(device=torch.device("cpu")),
    )
    resources = {"state": state, "later": _Blind(deps=("state",))}

    def reserve(batch):
        if bucket is not None and batch.step_context.slot_lease is None:
            batch.lease_slot(SlotLease(slot=1, bucket=bucket))
        return batch.step_context.slot_lease

    return make_engine(
        _resources=resources, _runner=StepRunner(resources, node_resources={"llm": list(resources)}),
        _order_after_pre_plans=lambda: None, reserve_replay_slot=reserve,
        _submodules={"llm": make_mgmt(_Decoder(), resources=resources, accelerator_graph_runner=SimpleNamespace(
            declare_inputs_for=lambda lease: [ARNodeInputs(input_seq_len=1)] * lease.bucket.bs,
            pad_inputs=lambda lease, inputs, uniform=None: inputs, step_ids=lambda lease, rids: tuple(rids),
            step_metadata=lambda lease, rids, info: info, plan_stream=lambda: None, release=lambda lease, rows: None,
        ))},
    )


class _NoEvent:
    def __init__(self, device=None):
        pass

    def record(self, stream=None):
        pass


def _boom(*args):
    raise ValueError("boom")


STEP = SimpleNamespace(node_name="llm", graph_walk="decode", output_signals=(), request_walks={})


def _step_of_a(tp_seq: int = -1) -> ExecutingBatch:
    return ExecutingBatch("llm", {"a": SimpleNamespace(request_id="a")}, _ctx("a"), tp_seq=tp_seq)


def _planned_ahead(monkeypatch, rank, tp_seq: int = -1) -> ExecutingBatch:
    """A step of request a, which ``rank`` has planned ahead."""
    monkeypatch.setattr(torch, "Event", _NoEvent)  # the CPU has none
    runner, batch = rank.engine_manager.get_engine("llm")._runner, _step_of_a(tp_seq)
    runner.ingest_request("a")
    assert rank.executor._preplan_spec(None, SimpleNamespace(node_batch=batch, scheduled_batch=STEP)) and runner.staged
    return batch


PLANNED = Future()
PLANNED.set_result(True)
MID_PLAN = "raised as it was planned, or its pre-plan dropped, which can leave some of its resources changed"


def _run_on_every_rank(ranks, batches) -> list[BaseException | None]:
    """What each rank's step raised."""
    with ThreadPoolExecutor(len(ranks)) as threads:
        runs = [threads.submit(rank.executor._body, STEP, batch, PLANNED)
                for rank, batch in zip(ranks, batches, strict=True)]
        return [run.exception() for run in runs]


def _next_slots(engines) -> list[int]:
    """The slot each rank gives the next request."""
    slots = []
    for engine in engines:
        state = engine._resources["state"]
        state.ingest_request("b")
        slots.append(state._alloc("b", "main").index)
    return slots


def test_a_raise_as_a_stage_is_promoted_leaves_none_of_it_to_the_next_step(monkeypatch) -> None:
    """Else the resources after the one that raised keep their share, and plan another step's rows from it."""
    engine = _rank_with_a_state()
    state, later = engine._resources.values()
    free, (rank,) = state.num_free_slots, make_tp_ranks(engine)
    batch = _planned_ahead(monkeypatch, rank)
    assert later._preplanned and state.num_free_slots == free - 1

    with monkeypatch.context() as broken, pytest.raises(ValueError, match="boom"):
        broken.setattr(state, "plan", _boom)
        rank.executor._body(STEP, batch, PLANNED)

    assert not later._preplanned and not state._preplanned and state.num_free_slots == free


@pytest.mark.parametrize("breaks", [
    pytest.param(({"state": "plan"}, {"later": "plan"}), id="on either side of the state's promotion"),
    pytest.param(({"state": "plan"}, {"later": "plan", "state": "clear_preplan"}), id="and one as it drops the rest"),
])
def test_ranks_that_raise_at_different_resources_as_they_promote_a_pre_plan_stop(monkeypatch, breaks) -> None:
    """The state gives its slot back when a pre-plan it hasn't promoted is dropped, as on rank 0, and can keep it once
    it has, as on the follower. Both fail the same request at the same stage. If they went on, the next one would get
    different slots."""
    engines = [_rank_with_a_state() for _ in breaks]
    ranks = make_tp_ranks(*engines)
    batches = [_planned_ahead(monkeypatch, rank, tp_seq=3) for rank in ranks]
    for engine, broken in zip(engines, breaks, strict=True):
        for key, call in broken.items():
            setattr(engine._resources[key], call, _boom)

    errors, slots = _run_on_every_rank(ranks, batches), _next_slots(engines)

    for error in errors:
        assert isinstance(error, SystemExit), f"a rank went on ({error!r}), and the next request got slots {slots}"
        assert MID_PLAN in str(error)


def test_a_rank_that_planned_a_step_ahead_and_one_that_didnt_stop_as_neither_can_replay_it(monkeypatch) -> None:
    """Each rank pre-plans or not by its own timing. The step is admitted on both, and its capture key isn't the one of
    the graph they leased. Rank 0 drops its pre-plan, and the state's slot with it. The follower keeps the slot its
    admit took."""
    engines = [_rank_with_a_state(bucket=BucketKey("decode", 1, 1, cg_key_info="another")) for _ in range(2)]
    ranks = make_tp_ranks(*engines)
    engines[1]._runner.ingest_request("a")

    errors = _run_on_every_rank(ranks, [_planned_ahead(monkeypatch, ranks[0], tp_seq=3), _step_of_a(tp_seq=3)])

    slots = _next_slots(engines)
    assert slots[0] != slots[1], "the ranks hold the same slots, so nothing is at stake"
    for error in errors:
        assert isinstance(error, SystemExit), f"a rank went on ({error!r}), and the next request got slots {slots}"
        assert MID_PLAN in str(error) and "cg_key_info() and declare_step disagree" in str(error.__cause__)


def test_ranks_that_raise_before_and_after_a_plan_restores_a_snapshot_stop() -> None:
    """Nothing is planned ahead, and both raise in the state's plan. Restoring a snapshot makes it the last to evict,
    which no teardown takes back, so the next one is saved over another snapshot on each rank."""
    pools = [_pool(world_size=2), _pool(world_size=2)]
    engines = [_rank_with_a_state(pool, bucket=None) for pool in pools]
    for pool, engine in zip(pools, engines, strict=True):
        _snapshot(pool, "older", A, 2 * PAGE, 1.0)
        _snapshot(pool, "newer", A[::-1], 2 * PAGE, 2.0)
        engine._runner.ingest_request("a")
        pool._take_snapshot("a", "main", [pool._kv.chain_key("older", "main", n) for n in (1, 2)], 2 * PAGE)
    pools[0]._apply_restores = pools[1]._build_addressing = _boom

    errors = _run_on_every_rank(make_tp_ranks(*engines), [_step_of_a(tp_seq=3) for _ in pools])

    for engine in engines:
        engine._runner.remove_request("a")
    evicted = [pool._reserve_snapshot() for pool in pools]
    assert evicted[0] != evicted[1], "the ranks evict the same snapshot, so nothing is at stake"
    for error in errors:
        assert isinstance(error, SystemExit), f"a rank went on ({error!r}), and the next snapshot replaced {evicted}"
        assert MID_PLAN in str(error)


def test_a_step_that_declares_an_unknown_resource_is_admitted_ahead_on_none() -> None:
    """Else the pages the known ones took stay reserved, with their rows marked in flight, and nothing gives them
    back: the step has no record of an admit yet."""
    kv = _manager()
    runner = StepRunner({"kv": kv, "attn": _Blind(deps=("kv",))})
    kv.ingest_request("a")
    _grow(kv, "a", PS)  # a full page, so the next token takes one
    free = kv._arena.num_free
    step = SubmoduleStep(steps={"kv": KVStep(), "unknown": ResourceStep()}, segments=[Segment("a", "main", 1)])
    step.set_ctx(_ctx("a", preplan=True))

    with pytest.raises(KeyError, match="unknown"):
        runner.pre_admit(step)

    held = kv._arena.num_free, kv._streams["a"]["main"].step_in_flight, kv._admit_reserved_pages
    assert held == (free, False, []), "the step's pages leaked"


def test_runner_clear_preplan_reaches_every_resource() -> None:
    runner, kv, attn = _runner()
    runner.pre_plan(_step("a", preplan=True))
    runner.clear_preplan()
    assert kv.events[-1] == "clear" and attn.events[-1] == "clear"
    assert runner.plan(_step("a")) == {"kv": "fresh", "attn": "fresh"}


class _Counting(_Blind):
    """Records admits as well, the way a real resource re-sweeps its rows."""

    def admit(self, step, ctx):
        self.events.append("pre_admit" if ctx.is_preplan else "admit")
        return super().admit(step, ctx)


def test_admit_of_a_pre_admitted_step_skips_the_resources_that_sweep_covered() -> None:
    kv, attn = _Counting(), _Counting(deps=("kv",))
    runner = StepRunner({"kv": kv, "attn": attn})
    staged = _step("a", preplan=True)
    assert runner.pre_admit(staged).ok
    runner.pre_plan(staged)

    # the same step reaches the GPU thread: nothing to admit again
    live = _step("a")
    assert runner.admit(live).ok
    assert kv.events == ["pre_admit", "pre_plan"]
    assert attn.events == ["pre_admit", "pre_plan"]
    assert runner.plan(live) == {"kv": "staged", "attn": "staged"}

    # the next step of the same shape was not pre-admitted: a full sweep
    assert runner.admit(_step("a")).ok
    assert kv.events[-1] == "admit" and attn.events[-1] == "admit"


def test_admit_of_a_foreign_step_still_sweeps_everything() -> None:
    kv, attn = _Counting(), _Counting(deps=("kv",))
    runner = StepRunner({"kv": kv, "attn": attn})
    staged = _step("a", preplan=True)
    assert runner.pre_admit(staged).ok
    runner.pre_plan(staged)
    assert runner.admit(_step("b", span=17, slot=None)).ok
    assert kv.events == ["pre_admit", "pre_plan", "clear", "admit"]
    assert attn.events == ["pre_admit", "pre_plan", "clear", "admit"]


class _RefusesOnce(StubResource):
    """Admits after KV, doesn't pre-plan, and refuses its first admit."""

    def __init__(self):
        self.refused = False

    def depends_on(self):
        return {"kv"}

    def admit(self, step, ctx):
        if self.refused:
            return AdmitOutcome(ok=True)
        self.refused = True
        return AdmitOutcome(ok=False, reason=AllocationFailed(
            message="ring full", pages_short=1, label="main", request_id="a",
        ))

    def plan(self, step, ctx):
        return None


def test_a_staged_step_refused_after_kv_retries_on_fresh_pages() -> None:
    """A retry of a refused staged step commits onto pages its stream holds."""
    m = _manager()
    m.ingest_request("a")
    _grow(m, "a", PS)
    runner = StepRunner({"kv": m, "ring": _RefusesOnce()})

    def step(preplan: bool) -> SubmoduleStep:
        s = SubmoduleStep(
            steps={
                "kv": KVStep(segments=(Segment("a", "main", PS),), commit=True),
                "ring": ResourceStep(),
            },
            segments=[Segment("a", "main", PS)],
        )
        s.set_ctx(_ctx("a", preplan=preplan))
        return s

    staged = step(preplan=True)
    assert runner.pre_admit(staged).ok
    runner.pre_plan(staged)
    stream = m._streams["a"]["main"]
    held = list(stream.page_indices)
    assert len(held) == 2 and stream.step_in_flight

    assert not runner.admit(step(preplan=False)).ok
    assert stream.page_indices == held[:1] and not stream.step_in_flight

    retry = step(preplan=False)
    assert runner.admit(retry).ok
    assert runner.plan(retry)["kv"]["main"].views[0].request_id == "a"
    runner.commit(retry)
    assert stream.stored_len == 2 * PS and len(stream.page_indices) == 2
