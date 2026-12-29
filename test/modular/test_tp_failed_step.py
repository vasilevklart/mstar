"""A step of a TP instance that fails on one rank alone stops that rank before the others wait on it for good.

A rank whose `prepare_inputs` fails a request takes it out of its step and runs the rest, or nothing when that was the
only row, and a rank whose step raises runs none of it. When every rank fails alike that is right: a prompt the model
refuses fails its request and the server goes on. When one rank does, the others run the step rank 0 sent and wait in
its collectives for a rank that never joins. So a rank with a failure asks the others before it goes on
(``Lockstep.check_failure``), and stops unless they report the same, from the same point: a rank that raised before its
all-reduce and one that raised with its own queued aren't alike, since the next all-reduce of the first would pair with
what the second left. Nor are two that hold different pages for the rows they failed. A rank that raised partway through
admitting a step, ahead of its turn or not, planning it or committing it can't tell which pages the others hold, and
stops without asking.

Two real ranks, on the acceptance harness of test_tp_read_failure_acceptance.py: the real ``Worker.run``,
``GpuStepBody``, ``Engine`` and gloo all-reduces. r0 runs in the first step. The failing one is the prompt step rank 0
builds beside it, whose read check passes on both ranks first. ``CommGroup.every_rank_reports`` runs on four ranks and
the groups ``init_dist`` makes.
"""

from __future__ import annotations

import datetime
import os
import time
import traceback
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import test_tp_read_failure_acceptance as acc
import torch
from test_tp_read_check import NODE, _four_rank_groups, _run_four_ranks

from mstar.distributed.communication import CommGroup, JointGroups, raised_in_collective
from mstar.engine.engine import StepStage
from mstar.engine.resources.base import Resource
from mstar.engine.resources.step import BucketKey, ResourceStep, SlotLease
from mstar.worker import lockstep as lockstep_mod

# well under the time a collective waits for its partner here
DEADLINE_S = 2.0
assert DEADLINE_S < acc.COLLECTIVE_S / 2
# a resource of every step, admitted and committed after its KV
LATER = "later"
# the pages of KV a row admitted ahead asks for
PAGES = 2
# the ``_Broken.breaks`` partway through an admit, a plan or a commit
SWEEPS = ("kv admit", "later admit", "kv plan", "later plan", "kv commit", "later commit")


@dataclass
class _Broken(acc.Scenario):
    kind: str = "text"
    fail: bool = False
    beside: bool = True
    # r1's part of its step, on the ranks ``on``: its "prepare_inputs" raises, its step's "loopback" lookup, before any
    # row is prepared, or "can_batch", after the last one, or "declare_step" does, or its "kv admit" with no pages
    # taken, or the "later admit" of the next resource with them taken, the same for "kv plan" and "later plan", its
    # "preprocess", or its "forward" before the all-reduce, or "queued" with the all-reduce launched, or the check of
    # its state calls ("check_calls"), its "kv commit" before anything is committed, or the "later commit" with the KV
    # committed, or "after" the commit; or an "input" of it is gone from the tensor store. "queued" and what comes after
    # it launch the all-reduce as NCCL does, without waiting.
    breaks: str = "prepare_inputs"
    on: tuple[int, ...] = (1,)
    # the same for the rank not in ``on``
    other_breaks: str | None = None
    # its step has no read check, so the plan thread admits it ahead, for a replay slot, and what breaks its admit
    # breaks there
    ahead: bool = False
    # no step's rows can be batched, so each row has its own forward and its own all-reduce
    one_by_one: bool = False
    # what raises on every rank that asks the others about a failure: "count", torch's count of a group's collectives,
    # or "report", the wait for the others
    cant_ask: str | None = None
    deadline_s: float = DEADLINE_S
    collective_s: float = acc.COLLECTIVE_S


class _Later(Resource):
    def __init__(self, kv):
        self.kv = kv

    @classmethod
    def build(cls, spec, info):
        raise NotImplementedError

    def depends_on(self):
        return {acc.KV}


def _broken_submodule(harness_class, breaks, one_by_one, launching):
    class _LLM(harness_class()):
        def prepare_inputs(self, graph_walk, fwd_info, inputs, **kwargs):
            if breaks == "prepare_inputs" and fwd_info.request_id == "r1":
                raise ValueError("boom")
            return super().prepare_inputs(graph_walk=graph_walk, fwd_info=fwd_info, inputs=inputs, **kwargs)

        def can_batch(self, batch, model_inputs):
            if breaks == "can_batch" and "r1" in batch.request_ids:
                raise ValueError("boom")
            return not one_by_one and super().can_batch(batch, model_inputs)

        def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
            if breaks == "declare_step" and "r1" in request_ids:
                raise ValueError("boom")
            step = super().declare_step(graph_walk, request_ids, inputs, **kwargs)
            return replace(step, steps={**step.steps, LATER: ResourceStep()})

        def preprocess(self, graph_walk, engine_inputs, inputs):
            if breaks == "preprocess" and "r1" in engine_inputs.request_ids:
                raise ValueError("boom")
            return super().preprocess(graph_walk, engine_inputs, inputs)

        def forward(self, graph_walk, engine_inputs, embeds):
            rid, = engine_inputs.request_ids
            return self.forward_batched(graph_walk, engine_inputs, embeds)[rid]

        def forward_batched(self, graph_walk, engine_inputs, embeds):
            if breaks == "forward" and "r1" in engine_inputs.request_ids:
                raise ValueError("boom")
            launching(list(engine_inputs.request_ids))
            launches = breaks in ("queued", "check_calls", "kv commit", "later commit", "after")
            if launches and "r1" in engine_inputs.request_ids:
                partial = torch.cat(embeds)
                self.queued = torch.distributed.all_reduce(partial, group=self.group.device_group, async_op=True)
                if breaks == "queued":
                    raise ValueError("boom")
                return {rid: {"new_token": [partial[:1, 0]]} for rid in engine_inputs.request_ids}
            return super().forward_batched(graph_walk, engine_inputs, embeds)

    return _LLM


def _lease_ahead(batch):
    """A replay slot for a step the plan thread takes, whose inputs aren't prepared yet."""
    if batch.inputs is None:
        bs = len(batch.request_ids)
        batch.lease_slot(SlotLease(0, BucketKey(batch.graph_walk, bs, bs * PAGES * acc.PAGE_SIZE)))
    return batch.step_context.slot_lease


def _raises(*args, **kwargs):
    raise RuntimeError("not supported by this backend")


def _rank_main(rank, scenario, inbox, outbox):
    from mstar.engine.engine import Engine
    from mstar.engine.resources import StepRunner
    from mstar.engine.resources.kv.manager import KVManager
    from mstar.engine.resources.step import SubmoduleStep
    from mstar.worker.lockstep import Lockstep
    from mstar.worker.micro_scheduler import MicroScheduler

    lockstep_mod._FAILURE_DEADLINE_S, acc.COLLECTIVE_S = scenario.deadline_s, scenario.collective_s
    breaks = scenario.breaks if rank in scenario.on else scenario.other_breaks
    harness_class = acc._submodule_class
    acc._submodule_class = lambda: _broken_submodule(
        harness_class, breaks, scenario.one_by_one, lambda rids: outbox.put(("all_reduce", rank, rids)),
    )
    make_engine = acc._engine

    def engine_with_later(rank, group, kv, *args):
        engine = make_engine(rank, group, kv, *args)
        engine._submodules[NODE].resources = engine._resources = {acc.KV: kv, LATER: _Later(kv)}
        engine._runner = StepRunner(engine._resources, node_resources={NODE: [acc.KV, LATER]})
        if scenario.ahead:
            row = SimpleNamespace(input_seq_len=PAGES * acc.PAGE_SIZE)
            engine._submodules[NODE].accelerator_graph_runner = SimpleNamespace(
                declare_inputs_for=lambda lease: [row] * lease.bucket.bs, step_ids=lambda lease, rids: rids,
                release=lambda lease, rows: None,
            )
            engine.reserve_replay_slot = _lease_ahead
        return engine

    acc._engine = engine_with_later
    if scenario.ahead:
        os.environ["MSTAR_PRE_PLAN_SPEC"] = "1"
        _Later.supports_preplan, Lockstep.step_reads = True, lambda self, node_batch: False
    if breaks == "input":
        ingest = acc._Graph.ingest_inputs_batch

        def losing(self, block, can_buffer):
            ingest(self, block, can_buffer)
            if self.landed["r1"]:
                self.landed["r1"]["text_inputs"] = [10 ** 9]

        acc._Graph.ingest_inputs_batch = losing
    if breaks == "after":
        collect = Engine._collect_outputs

        def collecting(self, *args, request_ids, **kwargs):
            if "r1" in request_ids:
                raise ValueError("boom")
            return collect(self, *args, request_ids=request_ids, **kwargs)

        Engine._collect_outputs = collecting
    if breaks == "loopback":
        loopback_rows = Engine._loopback_rows

        def looking_up(self, batch):
            if "r1" in batch.request_ids:
                raise ValueError("boom")
            return loopback_rows(self, batch)

        Engine._loopback_rows = looking_up
    if breaks == "check_calls":
        check_calls = SubmoduleStep.check_calls

        def checking_calls(self):
            if "r1" in self.ctx.request_ids:
                raise ValueError("boom")
            check_calls(self)

        SubmoduleStep.check_calls = checking_calls
    if breaks in SWEEPS:
        resource, call = breaks.split()
        cls = KVManager if resource == "kv" else _Later
        real = getattr(cls, call)

        def breaking(self, step, ctx):
            if "r1" not in ctx.request_ids:
                return real(self, step, ctx)
            arena = (self if resource == "kv" else self.kv)._arena
            outbox.put(("owners", rank, list(arena.owners_of(range(arena.max_num_pages)))))
            if scenario.breaks in SWEEPS and (scenario.on == (0, 1) or scenario.other_breaks in SWEEPS):
                # neither waits for the other before it stops, and the first to stop ends the run
                store = torch.distributed.distributed_c10d._get_default_store()
                store.set(f"raises/{rank}", "")
                store.wait(["raises/0", "raises/1"], datetime.timedelta(seconds=acc.RENDEZVOUS_S))
            raise ValueError("boom")

        setattr(cls, call, breaking)
    if scenario.cant_ask == "count":
        torch.distributed.ProcessGroup._get_sequence_number_for_group = _raises
    elif scenario.cant_ask == "report":
        CommGroup.every_rank_reports = _raises
    follow_beside, check = MicroScheduler.follow_beside, Lockstep.drop_rows_whose_read_failed

    def following(self, pending):
        batch = follow_beside(self, pending)
        if batch is not None:
            outbox.put(("beside", rank, list(batch.request_to_worker_graph)))
        return batch

    def checking(self, node_batch):
        check(self, node_batch)
        outbox.put(("checked", rank, list(node_batch.request_ids)))

    MicroScheduler.follow_beside, Lockstep.drop_rows_whose_read_failed = following, checking
    acc._rank_main(rank, scenario, inbox, outbox)


def _run(tmp_path, monkeypatch, **scenario) -> acc.Run:
    monkeypatch.setattr(acc, "_rank_main", _rank_main)
    scenario = _Broken(**scenario)
    run = acc._run(tmp_path, scenario)
    prompts = list(scenario.rids[1:])
    assert ("beside", 1, prompts) in run.notes, "the step didn't run beside r0's: " + run.summary()
    if scenario.breaks != "input" and not scenario.ahead:
        for rank in (0, 1):
            assert ("checked", rank, prompts) in run.notes, "its read check didn't pass: " + run.summary()
    return run


ONE_ROW, TWO_ROWS = ("r0", "r1"), ("r0", "r1", "r2")
MID_SWEEP = ", which can leave some of its resources changed and others not"


@pytest.mark.parametrize("rids, breaks, on", [
    pytest.param(ONE_ROW, "prepare_inputs", 1, id="the only row on the follower"),
    pytest.param(TWO_ROWS, "prepare_inputs", 1, id="one of two rows on the follower"),
    pytest.param(TWO_ROWS, "can_batch", 1, id="preparing the step on the follower"),
    pytest.param(TWO_ROWS, "forward", 1, id="the forward on the follower"),
    pytest.param(ONE_ROW, "prepare_inputs", 0, id="the only row on rank 0"),
])
def test_a_rank_whose_step_fails_alone_stops(tmp_path, monkeypatch, rids, breaks, on):
    """The other rank is in the step's all-reduce by then, which on GPUs has no timeout short of minutes. The failing
    rank ends the run itself, before that all-reduce gives up on it, and never joins it with fewer rows."""
    run = _run(tmp_path, monkeypatch, rids=rids, breaks=breaks, on=(on,))

    crash = str(run.crashed.get(on))
    assert "SystemExit" in crash and "here, and not on every rank" in crash, run.summary() + "\n" + crash
    assert run.elapsed < acc.COLLECTIVE_S, run.summary()
    assert not any(rank == on for rank, _ in run.collective_failures), run.summary()
    assert "r1" not in run.routed[1 - on], run.summary()


@pytest.mark.parametrize("on", [pytest.param(1, id="the follower"), pytest.param(0, id="rank 0")])
def test_a_rank_that_fails_a_row_alone_runs_no_row_after_it(tmp_path, monkeypatch, on):
    """The step's rows can't be batched. The failing rank never gets to r1's all-reduce, where the other one waits.
    Going on to r2's would pair it with r1's, whose shape differs."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks="forward", on=(on,), one_by_one=True)

    launched = [rids for tag, rank, rids in run.notes if tag == "all_reduce" and rank == on]
    assert launched == [["r0"]], f"rank {on} went on past the row it failed, into the all-reduces of {launched[1:]}"
    assert ("all_reduce", 1 - on, ["r1"]) in run.notes, run.summary()
    crash = str(run.crashed.get(on))
    assert "SystemExit" in crash and "here, and not on every rank" in crash, run.summary() + "\n" + crash
    assert run.elapsed < acc.COLLECTIVE_S and not {"r1", "r2"} & run.routed[1 - on].keys(), run.summary()


@pytest.mark.parametrize("breaks, one_by_one, failed", [
    ("prepare_inputs", False, {"r1"}), ("can_batch", False, {"r1", "r2"}), ("declare_step", False, {"r1", "r2"}),
    ("preprocess", False, {"r1", "r2"}), ("forward", False, {"r1", "r2"}), ("queued", False, {"r1", "r2"}),
    ("check_calls", False, {"r1", "r2"}), ("after", False, {"r1", "r2"}),
    ("prepare_inputs", True, {"r1"}), ("declare_step", True, {"r1", "r2"}), ("preprocess", True, {"r1"}),
    ("forward", True, {"r1"}), ("queued", True, {"r1"}), ("check_calls", True, {"r1"}), ("after", True, {"r1"}),
])
def test_a_step_that_fails_alike_on_every_rank_costs_its_own_requests(
    tmp_path, monkeypatch, breaks, one_by_one, failed,
):
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks=breaks, on=(0, 1), one_by_one=one_by_one)

    acc._healthy_ok(run)
    assert set(run.failed) == failed and all(run.torn_down(rid) for rid in failed), run.summary()
    assert all(run.completed(rid) for rid in set(TWO_ROWS) - failed), run.summary()
    assert run.elapsed < DEADLINE_S + acc.TRIGGER_S, "the ranks waited out the deadline: " + run.summary()


@pytest.mark.parametrize("one_by_one", [False, True], ids=["a step", "a row"])
@pytest.mark.parametrize("breaks, other", [
    pytest.param("after", "forward", id="after the forward, and before the all-reduce"),
    pytest.param("queued", "forward", id="in the forward, on either side of the all-reduce"),
    pytest.param("after", "queued", id="after the forward, and in it, with the same all-reduce launched"),
])
def test_ranks_that_raise_at_different_points_of_a_step_stop(tmp_path, monkeypatch, breaks, other, one_by_one):
    """Both ranks fail the same rows of the same step. But the follower has an all-reduce queued that rank 0 never
    joined, so the next one on rank 0 would pair with it. Where both have launched it, one hasn't run the rest of its
    forward."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks=breaks, other_breaks=other, one_by_one=one_by_one)

    for rank in (0, 1):
        crash = str(run.crashed.get(rank))
        assert "SystemExit" in crash and "here, and not on every rank" in crash, run.summary() + "\n" + crash
    assert not {"r1", "r2"} & (run.routed[0].keys() | run.routed[1].keys()), run.summary()


def test_ranks_that_raise_before_and_after_the_forward_of_one_step_stop(tmp_path, monkeypatch):
    """Rank 0 raises as it prepares the step, the follower with its forward launched."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks="after", other_breaks="can_batch")

    for rank, stage in enumerate((StepStage.PREPARE, StepStage.COMMITTED)):
        assert f"raised {stage} here, and not on every rank" in str(run.crashed.get(rank)), run.summary()


def test_ranks_that_raise_before_and_after_they_prepare_a_steps_rows_stop(tmp_path, monkeypatch):
    """Preparing a row cuts the lease of its cached prefix. Where every rank raises at the same point, the step costs
    only its own requests, as above."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks="can_batch", other_breaks="loopback")

    for rank in (0, 1):
        assert f"raised {StepStage.PREPARE} here, and not on every rank" in str(run.crashed.get(rank)), run.summary()


@pytest.mark.parametrize("on", [pytest.param(1, id="the follower"), pytest.param(0, id="rank 0")])
def test_ranks_that_fail_a_row_before_and_after_it_is_admitted_run_no_row_after_it(tmp_path, monkeypatch, on):
    """One rank's `prepare_inputs` fails r1, so its step is r2 alone. The other admits r1 and r2, and its `preprocess`
    fails r1. Neither has launched an all-reduce, so nothing but the stage tells the two apart. If both went on, r2
    would run alone on one rank, which can replay a graph captured for it, and row by row on the other."""
    run = _run(
        tmp_path, monkeypatch, rids=TWO_ROWS, breaks="preprocess", on=(on,), other_breaks="prepare_inputs",
        one_by_one=True,
    )

    for rank in (0, 1):
        launched = [rids for tag, its, rids in run.notes if tag == "all_reduce" and its == rank]
        assert launched == [["r0"]], f"rank {rank} went on past r1, into the all-reduces of {launched[1:]}"
        stage = StepStage.BEFORE if rank == on else StepStage.PREPARE
        assert f"failed r1 {stage} here, and not on every rank" in str(run.crashed.get(rank)), run.summary()


@pytest.mark.parametrize("breaks, stage, other, other_stage", [
    ("can_batch", "PREPARE", "later admit", "ADMIT"), ("declare_step", "DECLARE", "later admit", "ADMIT"),
    ("declare_step", "DECLARE", "preprocess", "BEFORE"), ("later admit", "ADMIT", "preprocess", "BEFORE"),
    ("check_calls", "AFTER", "later commit", "COMMIT"), ("kv commit", "COMMIT", "after", "COMMITTED"),
    ("check_calls", "AFTER", "after", "COMMITTED"),
])
def test_ranks_that_raise_with_other_pages_held_for_a_steps_rows_stop(
    tmp_path, monkeypatch, breaks, stage, other, other_stage,
):
    """The same all-reduces have launched on both, but one rank has admitted the rows, or committed them, and the other
    hasn't. Until the rows are removed, and for the pages a commit caches past that, the ranks would place and evict
    others apart."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks=breaks, other_breaks=other)

    stages = {1: stage, 0: other_stage}
    unasked = {rank for rank, at in stages.items() if at in ("ADMIT", "COMMIT")}
    # one that stops unasked ends the run, which can be before the other has waited for its report
    assert run.crashed.keys() >= (unasked or {0, 1}), "the ranks took the two for the same failure: " + run.summary()
    assert not run.failed, run.summary()
    for rank, crash in run.crashed.items():
        why = MID_SWEEP if rank in unasked else " here, and not on every rank"
        assert f"raised {StepStage[stages[rank]]}{why}" in crash, run.summary() + "\n" + crash


@pytest.mark.parametrize("one_by_one", [False, True], ids=["a step", "a row"])
@pytest.mark.parametrize("breaks, other", [("later admit", "kv admit"), ("later commit", "kv commit")])
def test_ranks_that_raise_at_different_resources_of_an_admit_or_a_commit_stop(
    tmp_path, monkeypatch, breaks, other, one_by_one,
):
    """Rank 0 raises before its KV manager admits or commits r1, the follower at the resource after it. Both raised in
    the same row and sweep, after the same all-reduces, and would report the same. But only the follower took pages for
    the rows, or cached the ones they filled, which later prompts then hit on it alone."""
    run = _run(
        tmp_path, monkeypatch, rids=TWO_ROWS, breaks=breaks, other_breaks=other, one_by_one=one_by_one,
        prefix_cache=True,
    )

    owners = {rank: owners for tag, rank, owners in run.notes if tag == "owners"}
    assert owners.keys() == {0, 1} and owners[0] != owners[1], "the ranks hold the same pages"
    assert run.crashed.keys() == {0, 1}, "the ranks took the two for the same failure: " + run.summary()
    for rank in (0, 1):
        assert MID_SWEEP in run.crashed[rank], run.summary() + "\n" + run.crashed[rank]
    assert not {"r1", "r2"} & (run.routed[0].keys() | run.routed[1].keys()), run.summary()


def test_ranks_that_raise_as_they_admit_a_step_ahead_of_its_turn_stop(tmp_path, monkeypatch):
    """On the plan thread, while r0's step runs. Neither rank goes on to admit the step again in its turn, which would
    find the pages the follower took already there."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks="later admit", other_breaks="kv admit", ahead=True)

    owners = {rank: owners for tag, rank, owners in run.notes if tag == "owners"}
    assert owners.keys() == {0, 1} and owners[0] != owners[1], "the ranks hold the same pages"
    assert run.crashed and all(MID_SWEEP in crash for crash in run.crashed.values()), run.summary()
    assert run.elapsed < DEADLINE_S + acc.TRIGGER_S, "the ranks waited for each other: " + run.summary()
    assert not {"r1", "r2"} & (run.routed[0].keys() | run.routed[1].keys()), run.summary()


@pytest.mark.parametrize("one_by_one", [False, True], ids=["a step", "a row"])
@pytest.mark.parametrize("breaks", SWEEPS)
def test_ranks_that_raise_at_the_same_resource_of_an_admit_a_plan_or_a_commit_stop_too(
    tmp_path, monkeypatch, breaks, one_by_one,
):
    """Neither can tell that the other raised there too."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks=breaks, on=(0, 1), one_by_one=one_by_one)

    assert run.crashed.keys() == {0, 1} and all(MID_SWEEP in crash for crash in run.crashed.values()), run.summary()
    assert run.elapsed < DEADLINE_S + acc.TRIGGER_S, "the ranks waited for each other: " + run.summary()


def test_a_rank_whose_all_reduce_times_out_beside_one_that_raised_stops(tmp_path, monkeypatch):
    """Rank 0 raises before its forward and waits for the follower to report the same. The follower's all-reduce gives
    up on rank 0 within that time, which is a raise in the same step, and isn't the same."""
    run = _run(
        tmp_path, monkeypatch, rids=TWO_ROWS, breaks="can_batch", on=(0,), collective_s=2.0, deadline_s=6.0,
    )

    # the run ends there, before rank 0's own wait does
    assert "SystemExit" in str(run.crashed.get(1)) and "raised in a collective" in run.crashed[1], run.summary()
    assert not run.failed, "the ranks took the two for the same failure: " + run.summary()


@pytest.mark.parametrize("on", [pytest.param((1,), id="the follower alone"), pytest.param((0, 1), id="every rank")])
@pytest.mark.parametrize("one_by_one", [False, True], ids=["a step", "a row"])
@pytest.mark.parametrize("cant_ask", ["count", "report"])
def test_a_rank_that_cant_ask_the_others_about_a_failure_stops(tmp_path, monkeypatch, cant_ask, one_by_one, on):
    """What it asks with raises, so it can't know whether the others failed too. Taken for a failed step like any
    other, that would let the rank go on without them."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks="forward", on=on, one_by_one=one_by_one, cant_ask=cant_ask)

    for rank in on:
        crash = str(run.crashed.get(rank))
        assert "SystemExit" in crash and "asking the other ranks about it raised RuntimeError" in crash, run.summary()
        assert "ValueError: boom" in crash and "not supported by this backend" in crash, crash
    assert run.elapsed < acc.COLLECTIVE_S and not {"r1", "r2"} & run.routed[1].keys(), run.summary()


def _chain(*errors: Exception, links: str) -> Exception:
    """The first of ``errors``, each with the next as its cause or context, and the last with the first."""
    for error, came_from in zip(errors, (*errors[1:], errors[0]), strict=True):
        setattr(error, links, came_from)
    return errors[0]


@pytest.mark.timeout(20)
@pytest.mark.parametrize("links", ["__cause__", "__context__"])
@pytest.mark.parametrize("length", [1, 2, 3])
def test_an_error_whose_causes_lead_back_to_it_is_still_told_apart(links, length):
    """Python lets an error be raised from itself, or from one that came from it. The walk over them runs on the GPU
    thread, where no deadline would end it."""
    ordinary = [ValueError(str(i)) for i in range(length)]
    assert not raised_in_collective(_chain(*ordinary, links=links))
    assert raised_in_collective(_chain(*ordinary, torch.distributed.DistBackendError("timed out"), links=links))


def test_an_error_raised_from_another_while_a_collectives_was_handled_is_the_collectives():
    with pytest.raises(ValueError) as raised:
        try:
            raise torch.distributed.DistBackendError("timed out")
        except torch.distributed.DistBackendError:
            raise ValueError("boom") from KeyError("r1")
    assert raised_in_collective(raised.value)


@pytest.mark.parametrize("stage, counted, stops", [
    ("PREPARE", False, None), ("DECLARE", False, None), ("BEFORE", False, None), ("FORWARD", True, None),
    ("AFTER", False, None), ("COMMITTED", False, None),
    ("FORWARD", False, "can't count"), ("REPLAY", True, "can't count"),
    ("ADMIT", True, "resources changed"), ("PLAN", True, "resources changed"),
    ("RELEASE", True, "resources changed"), ("COMMIT", True, "resources changed"),
])
def test_a_rank_that_cant_tell_what_its_step_left_stops_unasked(stage, counted, stops):
    """A captured graph's collectives, and a fused all-reduce, are in no process group's count. Before the forward none
    has launched, and after it all have. And a raise partway through an admit, a plan or a commit doesn't say which
    resources it changed."""
    asked, stage = [], StepStage[stage]
    group = CommGroup(my_global_rank=0, my_group_rank=0, group_members=[0, 1])
    if not counted:
        group._ar_fusion = {(torch.bfloat16, 8): object()}
    group.every_rank_reports = lambda event, timeout: asked.append(event) or True
    joint = JointGroups(tp_group=group, sp_group=CommGroup.trivial(), instance=group)
    lockstep = SimpleNamespace(
        _worker_id="worker_0", _parallel_groups=SimpleNamespace(get_joint_group_for_node=lambda node: joint),
    )
    step = SimpleNamespace(tp_seq=4, node_name=NODE, stage=stage, row=0)

    if stops is None:
        lockstep_mod.Lockstep.check_failure(lockstep, step, "raised", ValueError("boom"))
        assert len(asked) == 1 and stage in asked[0]
    else:
        with pytest.raises(SystemExit, match=stops):
            lockstep_mod.Lockstep.check_failure(lockstep, step, "raised", ValueError("boom"))
        assert not asked


def test_the_read_check_takes_out_a_row_whose_input_one_rank_no_longer_holds(tmp_path, monkeypatch):
    """The follower built the step without r1. The check of the reads carries that to rank 0, so both ranks run r2
    alone and nobody stops."""
    run = _run(tmp_path, monkeypatch, rids=TWO_ROWS, breaks="input")

    acc._healthy_ok(run)
    assert set(run.failed) == {"r1"} and run.torn_down("r1") and run.completed("r2"), run.summary()


def _report_rank(rank, port, out):
    import torch.distributed as dist
    try:
        joint = _four_rank_groups(rank, {"tp_size": 2, "sp_size": 2}, port).get_joint_group_for_node(NODE)
        wait, short = datetime.timedelta(seconds=acc.RENDEZVOUS_S), datetime.timedelta(seconds=1)
        alike = joint.every_rank_reports("a", wait)
        joint.instance.barrier()
        kept = joint.instance.store.check(["ranks [0, 1, 2, 3] a/0"])
        started = time.monotonic()
        differs = joint.every_rank_reports("b" if rank else "c", short)
        silent = rank != 3 and joint.every_rank_reports("d", short)
        waited = time.monotonic() - started
        out.put((rank, alike, kept, differs, silent, waited < 5, joint.agree([rank]), joint.collectives()))
        dist.destroy_process_group()
    except BaseException:
        out.put((rank, "crash", traceback.format_exc()))


def test_a_rank_that_stays_silent_or_reports_something_else_holds_up_no_vote():
    """Over TP2 x SP2, so over the whole instance: one event on every rank, then another on rank 0 alone, then one
    rank 3 doesn't report, after which the ranks still vote. What every rank has seen is gone from the store."""
    results = _run_four_ranks(_report_rank, lambda rank, port: (port,))
    counts = results[0].pop()
    assert sum(counts) >= 2, "the barrier and the vote are counted"
    assert {rank: result for rank, result in results.items() if rank} == {
        rank: [True, False, False, False, True, [0], counts] for rank in range(1, 4)
    }
    assert results[0] == [True, False, False, False, True, [0]]
