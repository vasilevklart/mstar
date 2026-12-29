"""Both ranks of a TP instance launch the next step while the last one runs, also when the walk changes.

Rank 0 yields from decode to a prompt, or back, by building that step beside the one in flight: it reads nothing of
it. A follower that took such a step only after it had post-processed the one before left its GPU idle in between, and
rank 0's with it, since rank 0 waits for the follower in the step's read check and in its collectives. So rank 0 names
the step it built beside (``ScheduleTPNode.beside_seq``), and the follower builds it there too.

One process holds the real conductor and both ranks' real main loops, message handling, scheduler, lockstep,
speculation, postprocess and graph runtime. The messages between them go through a queue each, and a follower that
waits lets rank 0 run, so a run is the same every time. Only the model is a stub: it returns, per row, what the row's
walk outputs. Each rank logs what it launches and finishes, and the logs have to be the same.
"""

import random
import tempfile
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_tp_read_failure_acceptance as acc
import torch
import yaml
from rust_runtime import Inboxes, build_runtime
from test_micro_scheduler import _SizedEngine

import mstar.conductor.conductor as conductor_mod
from mstar.communication.tensors import SharedMemoryCommunicationManager
from mstar.conductor.conductor import Conductor
from mstar.conductor.request_info import WalkStep
from mstar.distributed.base import ShardingConfig
from mstar.distributed.communication import CommGroup
from mstar.engine.resources import StepRunner
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.step import BucketKey, RequestOffloading, ResourceStep, SlotLease
from mstar.model.glm52.submodules import Glm52LLMSubmodule
from mstar.model.multimodal import media_walks
from mstar.model.submodule_base import BatchedModelOutput, ChunkingPolicy, InputSeqLenInfo
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.model import StubModel
from mstar.testing_utils.resource import StubResource
from mstar.testing_utils.worker import make_worker
from mstar.utils.ipc_format import (
    AbortRequest,
    ConductorMessage,
    ConductorMessageType,
    MoveKind,
    NewRequestConductor,
    OffloadDelta,
    ReadsDone,
    WorkerMessageType,
)
from mstar.utils.threads import InlineExecutor
from mstar.worker import speculation as speculation_mod
from mstar.worker import step_pipeline as pipeline_mod
from mstar.worker.chunk_loops import ChunkLoops
from mstar.worker.node_manager_utils import RequestStateManager
from mstar.worker.stream_buffers import StreamBufferManager

NODE, PREFILL, DECODE, PART = "LLM", "prefill_text", "decode", "default"
CLIENT = Conductor.PREPROCESS_WORKER
BUDGET = 256


class _Model(StubModel):
    """A text decoder whose prompts, cut to ``BUDGET`` tokens a step, take steps of their own."""

    def get_graph_walk_graphs(self):
        return media_walks(max_iters=1 << 20)

    def get_chunking_policies(self):
        return {NODE: (ChunkingPolicy(walks=(PREFILL,), chunkable=True),)}

    def get_default_sharding_config(self):
        return ShardingConfig(groups=[], tp_enabled_nodes={NODE}, shard_dim={})

    def walk_plan(self, *args, **kwargs):
        return [WalkStep(PREFILL), WalkStep(DECODE, bind={"text_inputs": "new_token"})]


class _Engine(_SizedEngine):
    """Runs nothing, and holds no pages. ``pages`` logs what would move them: rank 0 journals a move with each step it
    sends, which the follower replays, and each rank frees a request's pages as it removes it."""

    def __init__(self):
        super().__init__(unready=(), max_batch_tokens=BUDGET)
        self.engine, self.publisher_nodes = self, {}
        self.pages: list[tuple] = []
        self.wire_id = None

    def supports_chunked_prefill(self, node_name, graph_walk):
        return graph_walk == PREFILL

    def input_sequence_len(self, node_name, graph_walk, request_info, inputs, rid=None):
        return InputSeqLenInfo(len(inputs["text_inputs"][0]))

    def admit_awaits_counts(self, node_name):
        return False

    def speculative_input_seq_len(self, node_name, graph_walk, request_info, prev_seq_len):
        return 1

    def inline_signals(self, node_name, graph_walk):
        return {}

    def device_loopback_signals(self, node_name, graph_walk):
        return ()

    def check_stop_for_batch(self, batch, outputs, host_rows=None):
        return {}

    def owes_moves(self):
        return False

    def prefix_cache_open(self, node_name):
        return False

    def decide_cached_prefix(self, node_batch):
        return {}

    page_trails = decide_cached_prefix

    def take_resident_delta(self):
        self.pages.append(("move", len(self.pages)))
        moves = OffloadDelta.new()
        moves.add(MoveKind.RESERVE, "", "kv", self.pages[-1][1])
        return moves

    def apply_resident_delta(self, moves, rebuilds, caught_up):
        while (move := moves.pop_left()) is not None:
            self.pages.append(("move", move.count))
        return True

    def remove_request(self, rid):
        self.pages.append(("remove", self.wire_id(rid)))
        return set()

    def _nothing(self, *args, **kwargs):
        return None

    step_finished = after_output_copy = materialize_publish = release_chunk_inputs = release_cached_prefix = _nothing
    add_request = apply_held_corrections = drop_cached_prefix = give_back_cached_prefix = _nothing
    start_host_copy = stop_growing = _nothing


def _glm52_captures():
    """An engine that asks GLM-5.2, with MTP and prompts in chunks, which captured graph a prompt step replays. The
    only prompt graph captured is for prompts that end in the step, so a step with any other prompt runs eager."""
    glm52 = SimpleNamespace(mtp_k=2, config=SimpleNamespace(dsa_long_context=True))
    walks = {PREFILL: "prefill", DECODE: "decode"}
    return make_engine(_submodules={NODE: make_mgmt(
        SimpleNamespace(cg_key_info=lambda walk, *args, **kwargs: Glm52LLMSubmodule.cg_key_info(
            glm52, walks[walk], *args, **kwargs,
        )),
        accelerator_graph_runner=SimpleNamespace(lease_slot=lambda **asked: None),
    )})


class _Bus:
    """A queue of messages per process."""

    def __init__(self):
        self.queues = defaultdict(deque)
        self.let_others_run = {}

    def endpoint(self, me: str) -> SimpleNamespace:
        def take():
            queue = self.queues[me]
            messages = list(queue)
            queue.clear()
            return messages

        def wait_for_work(ms):
            if ms <= 10:
                return  # an idle pass
            for _ in range(50):
                if self.queues[me]:
                    return
                self.let_others_run[me]()
            raise TimeoutError(f"{me} waits for a message no one will send")

        return SimpleNamespace(
            send=lambda peer, msg: self.queues[peer].append(msg), get_all_new_messages=take,
            wait_for_work=wait_for_work,
        )


class _Rank:
    """A worker, whose main loop runs a pass at a time."""

    def __init__(self, me: str, ranks: list[str], bus: _Bus, conductor: Conductor, tmp_path, async_sched: bool):
        others = [peer for peer in ("conductor", "api_server", *ranks) if peer != me]
        self.inboxes = Inboxes(me, tmp_path / me, peers=others)
        self.bus, leads = bus, me == ranks[0]
        wgs = conductor._per_worker_graphs[me]
        walks = {wg.worker_graph_id: set(wg.graph_walks) for wg in wgs}
        self.rt = build_runtime(
            inboxes=self.inboxes, my_worker_id=me, my_worker_graphs=wgs, all_wg_ids_to_graph_walks=walks,
            all_wg_ids_to_dyn_loops={wg.worker_graph_id: set(wg.section.get_loops()) for wg in wgs},
            all_wg_ids_to_nodes=dict.fromkeys(walks, {NODE}), node_to_partition={NODE: PART},
            sharding_config=conductor.per_worker_sharding_config[me], combined_walk_of={},
        )
        self.rt.set_node_metadata(
            parallel_nodes={NODE}, parallel_leader_nodes={NODE} if leads else set(),
            tp_async_nodes={NODE} if async_sched else set(),
        )
        self.tensors = SharedMemoryCommunicationManager(
            my_entity_id=me, hostname="localhost", device="cpu", communicator=bus.endpoint(me),
            shm_dir=str(tmp_path / "shm"),
        )
        self.tensors.tensor_store = self.rt.tensor_store
        state, engine = RequestStateManager(node_to_partition={NODE: PART}), _Engine()
        self.w = make_worker(
            worker_id=me, graph_runtime=self.rt, tensor_manager=self.tensors, request_state=state,
            streams=StreamBufferManager(state, self.tensors, []), engine_manager=engine, communicator=bus.endpoint(me),
            wakeup_event=SimpleNamespace(drain=lambda: None, register_future=lambda f: None, register_futures=list),
            parallel_groups=SimpleNamespace(), node_names={NODE}, parallel_nodes={NODE},
            parallel_leader_nodes={NODE} if leads else set(), is_tp_follower=not leads,
            all_wg_nodes=dict.fromkeys(walks, {NODE}), chunk_loops=ChunkLoops.from_graphs(wgs),
            async_sched=(async_sched, None),
        )
        engine.get_engine = lambda node: engine
        engine.wire_id, self.pages = self.rt.get_rid_string, engine.pages
        self.w.lockstep._followers = {NODE: ranks[1:]} if leads else {}
        gpu = InlineExecutor()
        self.w.executor._gpu_pool = SimpleNamespace(submit=lambda body, *step: gpu.submit(self._forward, *step))
        # ("launch", n, walk, rows) and ("finish", n) of the n-th step this rank launched, and the loop counters each
        # launch hands the model, by row
        self.log: list[tuple] = []
        self.loops: list[dict[str, dict[str, int]]] = []
        # the key of the captured graph each launched step asks for
        self.graphs: list[str | None] = []
        self._captures = _glm52_captures()
        self._launched: dict[int, int] = {}
        self._postprocess, self.w.executor.postprocess = self.w.executor.postprocess, self._finish
        # what a test breaks: the steps whose forward raises, whose postprocess does, and whose admit is refused
        self.forward_raises, self.finish_raises, self.refuses = lambda n, rows: False, lambda n: False, lambda n: False

    def _forward(self, batch, node_batch, plan_future):
        n = self._launched[id(batch)] = len(self._launched)
        rows = {self.rt.get_rid_string(rid): batch.walk_of(rid) for rid in node_batch.request_ids}
        self.log.append(("launch", n, batch.graph_walk, tuple(rows)))
        metadata = node_batch.per_request_input_metadata
        self.loops.append({
            self.rt.get_rid_string(rid): dict(metadata[rid].dynamic_loop_iter_counts) for rid in node_batch.request_ids
        })
        self._captures.reserve_replay_slot(node_batch)
        self.graphs.append(node_batch.cg_key_info)
        self.pages.append(self.log[-1])
        self._keep = getattr(self, "_keep", []) + [batch]  # so no later batch gets its id
        node_batch.commit_done.set()
        if self.refuses(n):
            node_batch.register_admit_error(RequestOffloading("offloading", "main", next(iter(rows))), "kv")
            return BatchedModelOutput(per_rid_outputs={rid: {} for rid in node_batch.request_ids})
        if self.forward_raises(n, rows):
            raise RuntimeError("CUDA error")
        name = {PREFILL: "new_token", DECODE: "text_inputs"}
        return BatchedModelOutput(per_rid_outputs={
            rid: {name[batch.walk_of(rid)]: [torch.tensor([7])]} for rid in node_batch.request_ids
        })

    def _finish(self, step, outputs, **kwargs):
        n = self._launched[id(step.batch)]
        self.log.append(("finish", n))
        if self.finish_raises(n):
            raise RuntimeError("boom")
        self._postprocess(step, outputs, **kwargs)

    def run_pass(self) -> None:
        """A pass as ``StepPipeline.run`` makes it, its error handling included."""
        class _Stop(BaseException):
            pass

        pipeline, one_pass = self.w.pipeline, self.w.pipeline._pass

        def once():
            if hasattr(once, "ran"):
                raise _Stop
            once.ran = True
            one_pass()

        pipeline._pass = once
        try:
            pipeline.run()
        except _Stop:
            pass
        finally:
            pipeline._pass = one_pass
        for peer, message in self.inboxes.take():       # what the runtime sent itself
            self.bus.queues[peer].append(message)

    def steps(self) -> list[tuple]:
        return [entry[1:] for entry in self.log if entry[0] == "launch"]

    def switches(self, start: int = 0) -> dict[tuple[str, str], list[bool]]:
        """Each change of walk from step ``start`` on, and whether the new walk's step launched before the last step
        finished."""
        at = {entry[:2]: i for i, entry in enumerate(self.log)}
        found = defaultdict(list)
        for (last, walk, _), (n, next_walk, _) in zip(self.steps(), self.steps()[1:], strict=False):
            if last >= start and walk != next_walk:
                found[walk, next_walk].append(at["launch", n] < at.get(("finish", last), len(self.log)))
        return dict(found)


class _Server:
    """The conductor, the ranks of one instance and their clients."""

    def __init__(self, tmp_path, monkeypatch, async_sched=True, ranks=2):
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump({
            "max_seq_len": 1 << 20,
            "node_groups": [{"node_names": [NODE], "ranks": list(range(ranks)), "tp_size": ranks}],
        }))
        bus = self.bus = _Bus()
        monkeypatch.setattr(Conductor, "_launch_workers", lambda self: None)
        monkeypatch.setattr(conductor_mod, "make_communicator", lambda **kw: bus.endpoint("conductor"))
        monkeypatch.setattr("mstar.worker.step_pipeline._time.sleep", lambda s: None)
        self.conductor = Conductor(_Model(), str(config), socket_path_prefix=str(tmp_path / "s"))
        names = [f"worker_{rank}" for rank in range(ranks)]
        self.ranks = [_Rank(me, names, bus, self.conductor, tmp_path, async_sched) for me in names]
        self.zero, self.one = self.ranks[:2]
        for rank in self.ranks:
            rank.w.pipeline.executor.start = rank.w.pipeline.executor.pin_this_thread = lambda: None
        for me in names[1:]:
            bus.let_others_run[me] = lambda: self.run(1, follower=False)
        self.prompts = SharedMemoryCommunicationManager(
            my_entity_id=CLIENT, hostname="localhost", device="cpu", communicator=bus.endpoint(CLIENT),
            shm_dir=str(tmp_path / "shm"),
        )
        self._requests = 0
        self.tokens: dict[str, int] = {}
        # how many of its passes the conductor takes to get to a worker's report of a failure
        self.failures_take = 0
        self._inbox: list[list] = []

    def chat(self, tokens: int) -> str:
        """A client sends a prompt of ``tokens`` tokens."""
        self._requests += 1
        wire = f"chat-{self._requests}"
        self.tokens[wire] = tokens
        signals = self.prompts.store_and_return_tensor_info(wire, {"text_inputs": [torch.arange(tokens)]})
        self.prompts.register_for_send(wire, signals["text_inputs"])
        self._tell_conductor(ConductorMessageType.NEW_REQUEST, NewRequestConductor(
            request_id=wire, initial_signals=signals, initial_input_modalities=["text"],
            initial_output_modalities=["text"], input_metadata={}, model_kwargs={},
        ))
        return wire

    def hang_up(self, wire: str) -> None:
        self._tell_conductor(ConductorMessageType.ABORT_REQUEST, AbortRequest(request_id=wire))

    def _tell_conductor(self, kind, body) -> None:
        self.bus.queues["conductor"].append(ConductorMessage(message_type=kind, body=body))

    def run(self, passes: int, follower: bool = True) -> None:
        """``passes`` of rank 0's main loop, each followed by one of each follower's."""
        for _ in range(passes):
            self._run_conductor()
            self.zero.run_pass()
            for rank in self.ranks[1:] if follower else ():
                rank.run_pass()

    def catch_up(self) -> None:
        """The follower runs until it has launched every step rank 0 has."""
        for _ in range(200):
            if len(self.one.steps()) >= len(self.zero.steps()):
                return
            self.one.run_pass()
        raise AssertionError(f"the follower never ran {self.zero.steps()[len(self.one.steps())]}")

    def _run_conductor(self) -> None:
        """What `Conductor.run` does with the messages it finds."""
        for message in self.bus.endpoint(CLIENT).get_all_new_messages():
            if message.message_type == WorkerMessageType.DRAIN_REQUEST:
                self._tell_conductor(ConductorMessageType.READS_DONE, ReadsDone(message.body.request_id, CLIENT))
        done = []
        for message in self.bus.endpoint("conductor").get_all_new_messages():
            fails = message.message_type == ConductorMessageType.FAIL_REQUESTS
            self._inbox.append([self.failures_take if fails else 0, message])
        waiting, self._inbox = self._inbox, []
        for passes, message in waiting:
            if passes:
                self._inbox.append([passes - 1, message])
            else:
                self.conductor._route_message(message, done)
        for wire, partition in done:
            self.conductor._process_done_forward(wire, partition)

    def decoding(self) -> set[str]:
        """The chats of the last decode step, once both ranks have run the same steps."""
        self.catch_up()
        assert self.one.steps() == self.zero.steps()
        return next((set(rows) for _, walk, rows in reversed(self.zero.steps()) if walk == DECODE), set())

    def failed(self) -> set[str]:
        """The chats of the steps whose forward raised."""
        raised = self.zero.forward_raises
        return {wire for n, _, rows in self.zero.steps() if raised(n, rows) for wire in rows}


@pytest.fixture
def serve(monkeypatch):
    # not pytest's folder, whose name is too long for a socket's path
    with tempfile.TemporaryDirectory() as folder:
        yield lambda **kwargs: _Server(Path(folder), monkeypatch, **kwargs)


def _talk(server) -> set[str]:
    """Two chats that decode."""
    chats = {server.chat(1), server.chat(1)}
    server.run(6)
    assert server.decoding() == chats
    return chats


def _switch(server, prompts=4) -> set[str]:
    """Prompts that arrive one by one, so the ranks go to a prompt and back each time."""
    chats = set()
    for _ in range(prompts):
        chats.add(server.chat(100))
        server.run(5)
    return chats


def test_both_ranks_launch_a_switched_step_while_the_last_one_runs(serve):
    server = serve()
    chats = _talk(server)
    start = len(server.zero.steps())

    chats |= _switch(server)

    assert server.zero.log == server.one.log
    for rank in server.ranks:
        switches = rank.switches(start)
        assert len(switches[DECODE, PREFILL]) >= 3 and len(switches[PREFILL, DECODE]) >= 3
        assert all(switches[DECODE, PREFILL]) and all(switches[PREFILL, DECODE]), rank.log
    assert server.decoding() == chats


def test_with_async_scheduling_off_every_step_waits_for_the_last(serve):
    server = serve(async_sched=False)

    chats = _talk(server) | _switch(server)

    assert server.zero.log == server.one.log
    assert not any(any(early) for early in server.one.switches().values())
    assert server.decoding() == chats


@pytest.mark.parametrize("walk", [DECODE, PREFILL])
def test_a_step_that_raises_on_every_rank_leaves_the_one_beside_it_to_run(serve, walk):
    """The forward of the step a switch leaves raises on both ranks. Its rows fail, and the step beside it, which rank
    0 sent before it could know, runs on both."""
    first, second = serve(), None
    chats = _talk(first)
    start = len(first.zero.steps())
    chats |= _switch(first, prompts=2)
    # the same run again, now with the last step of ``walk`` ahead of a switch broken
    steps = first.zero.steps()
    broken = max(n for n, _, _ in steps[start:-1] if steps[n][1] == walk != steps[n + 1][1])

    second = serve()
    for rank in second.ranks:
        rank.forward_raises = lambda n, rows: n == broken
    _talk(second)
    _switch(second, prompts=2)
    later = second.chat(1)
    second.run(8)

    assert second.zero.steps()[:broken + 2] == steps[:broken + 2], "the step beside the broken one ran"
    assert second.failed() == set(steps[broken][2])
    assert second.decoding() == {*chats, later} - second.failed()
    assert second.zero.log == second.one.log


def _fails_a_decode_step(server, ranks, at: str) -> set[str]:
    """Each of ``ranks`` fails the same decode step once its forward ran. Returns the rows it fails, once it has."""
    start, done, failed = len(server.zero.steps()) - 1, [], set()

    def fails(rank, n) -> bool:
        """Whether step ``n`` is the one: at a switch the last before a prompt step, and in the chain one whose rows go
        on, with that next step launched."""
        step, after = rank.steps()[n], rank.steps()[n + 1:]
        if n < start or step[1] != DECODE or rank in done:
            return False
        if "switch" in at and not (after and after[0][1] == PREFILL):
            return False
        if "chain" in at and not (after and after[0][1:] == step[1:]):
            return False
        done.append(rank)
        failed.update(step[2])
        return True

    def raising(real, rank):
        def call(*args):
            if rank.w.pipeline.pending is not None and fails(rank, len(rank.steps()) - 1):
                raise RuntimeError("boom")
            return real(*args)
        return call

    def check_stop(rank):
        def check(batch, outputs, host_rows=None):
            if fails(rank, rank.log[-1][1]):
                for rid in batch.request_ids:
                    batch.register_failure(rid, RuntimeError("boom"))
            return {}
        return check

    for rank in ranks:
        if at.startswith("stop check"):
            rank.w.engine_manager.check_stop_for_batch = check_stop(rank)
        elif at == "preamble":  # the step runs, and the decision on the next one is still to come
            rank.w.ingest.check_ready_tensors = raising(rank.w.ingest.check_ready_tensors, rank)
        else:
            rank.finish_raises = lambda n, rank=rank: fails(rank, n)
    return failed


# where a step whose forward ran on every rank can still fail on one: as it is post-processed, with the next step
# launched or, with async scheduling off, without; in its stop check; and before the decision on the next step is in
FAILS_AT = [(True, "switch"), (True, "chain"), (True, "stop check at a switch"), (True, "stop check in the chain"),
            (True, "preamble"), (False, "end"), (False, "stop check")]


@pytest.mark.parametrize("async_sched, at", FAILS_AT)
def test_a_follower_stops_at_a_step_of_rows_it_failed_alone(serve, at, async_sched):
    """The follower fails a decode step rank 0 finished, and the conductor takes a few passes to tell rank 0. Until
    then rank 0 sends the rows' next step and waits in it. The follower never made that step's inputs."""
    server = serve(async_sched=async_sched)
    talkers = _talk(server)
    server.failures_take = 4
    failed = _fails_a_decode_step(server, [server.one], at)
    if "switch" in at:
        server.chat(100)

    with pytest.raises(SystemExit, match="failed on this rank alone") as stop:
        server.run(12)
        server.catch_up()

    ran = len(server.one.steps())
    assert failed == talkers and server.zero.steps()[:ran] == server.one.steps()
    # the forward here has no collectives to hold rank 0 up, so it can go on past a step the follower skipped
    assert f"step seq {ran} " in str(stop.value), "the follower skipped a step of rank 0's before it stopped"
    assert talkers & set(server.zero.steps()[ran][2]), "it stopped at a step of other rows"


@pytest.mark.parametrize("refused", [False, True], ids=["it runs", "its admit is refused"])
def test_a_row_the_followers_stop_check_fails_ends_with_the_step_that_already_holds_it(serve, refused):
    """That step was launched before the check, so it runs out on both ranks and routes the row on the follower too. But
    the follower's graph never took the step the check failed, so it counts the row's loop one behind rank 0, and must
    not run the row again. Nor when every rank refuses that step, and rank 0 sends its rows once more."""
    server = serve()
    talkers = _talk(server)
    server.failures_take = 4
    failed, holds = _fails_a_decode_step(server, [server.one], "stop check in the chain"), []
    fails = server.one.w.engine_manager.check_stop_for_batch

    def check(*args, **kwargs):
        stops = fails(*args, **kwargs)
        if failed and not holds:
            holds.append(len(server.one.steps()) - 1)
        return stops

    server.one.w.engine_manager.check_stop_for_batch = check
    if refused:  # the step after the first whose rows this test fails, which is the first it checks
        first = len(server.one.steps()) - 1
        for rank in server.ranks:
            rank.refuses = lambda n: n == first + 1

    with pytest.raises(SystemExit, match="failed on this rank alone") as stop:
        for _ in range(12):
            server.run(1)
            ran = min(len(rank.loops) for rank in server.ranks)
            for n, (zero, one) in enumerate(zip(server.zero.loops[:ran], server.one.loops[:ran], strict=True)):
                assert one == zero, f"step {n} runs with loop counters {one} on the follower, {zero} on rank 0"
        server.catch_up()

    ran = len(server.one.steps())
    assert failed == talkers == set(server.one.steps()[holds[0]][2]) and holds == [ran - 1], "it ran another step"
    assert f"step seq {ran} " in str(stop.value) and talkers <= set(server.zero.steps()[ran][2])


@pytest.mark.parametrize("at", ["switch", "chain", "stop check at a switch"])
def test_a_followers_own_error_in_a_step_costs_that_step_alone_if_rank_0_hears_of_it_in_time(serve, at):
    """At a switch, rank 0 goes on from the prompt step it launched beside the failed one, so the follower does too."""
    server = serve()
    talkers = _talk(server)
    failed = _fails_a_decode_step(server, [server.one], at)
    if "switch" not in at:
        server.run(3)
    prompt = server.chat(100)
    server.run(12)
    later = server.chat(1)
    server.run(12)

    assert failed == talkers
    assert server.decoding() == {prompt, later}


@pytest.mark.parametrize("fails_on", [slice(2), slice(1)], ids=["every rank", "rank 0"])
@pytest.mark.parametrize("async_sched, at", FAILS_AT)
def test_a_step_rank_0_fails_after_its_forward_stops_none(serve, at, async_sched, fails_on):
    """Alone or with the follower. However late the conductor is, rank 0 sends the step's rows no more. At a switch it
    also gives up the prompt step it launched beside the failed one."""
    server = serve(async_sched=async_sched)
    talkers = _talk(server)
    server.failures_take = 4
    failed = _fails_a_decode_step(server, server.ranks[fails_on], at)
    if "switch" not in at:
        server.run(3)
    prompt = server.chat(100)
    server.run(16)
    later = server.chat(1)
    server.run(16)

    assert failed == talkers
    assert server.decoding() == ({later} if at == "switch" else {prompt, later})


def test_a_follower_that_drops_a_step_it_took_beside_another_stops(serve):
    """Rank 0 runs the step whatever happens here, so a follower that can't launch it must not go on without it."""
    server = serve()
    _talk(server)
    settle = server.one.w.speculator.settle

    def raises(speculation, success, **kwargs):
        if speculation.is_yield_away and success:
            raise RuntimeError("boom")
        settle(speculation, success, **kwargs)

    server.one.w.speculator.settle = raises
    server.chat(100)

    with pytest.raises(SystemExit, match="that the other ranks run"):
        server.run(6)


def _raise_after(server, monkeypatch, name: str, walk: str) -> None:
    """The follower raises once ``name`` has done its part of building a step of ``walk``."""
    lockstep, services = server.one.w.lockstep, server.one.w.pipeline._services
    walk_of = {
        "pop_ready_rids": lambda popped, node, walk, *args: popped and walk,
        "pop_follow_head": lambda head: head.request_ids and head.graph_walk,
        "cap_chunk_loops": lambda _, batch: batch.graph_walk,
        "build_executing_batch": lambda _, its, batch: its is services and batch.graph_walk,
    }[name]

    def raising(real):
        def call(*args, **kwargs):
            done = real(*args, **kwargs)
            if walk_of(done, *args) == walk:
                raise RuntimeError("boom")
            return done
        return call

    for owner in (pipeline_mod, speculation_mod) if name == "build_executing_batch" else (lockstep,):
        monkeypatch.setattr(owner, name, raising(getattr(owner, name)))


@pytest.mark.parametrize("name", ["pop_ready_rids", "pop_follow_head", "cap_chunk_loops", "build_executing_batch"])
@pytest.mark.parametrize("path", ["beside", "fallback", "serial"])
def test_a_follower_that_raises_while_it_builds_a_step_stops(serve, monkeypatch, path, name):
    """Rank 0 has launched the prompt step, and the follower has popped the step's rows. It has no way to build the
    step again, so it must not go on without it, whether it took the step beside the last one, fell back to taking it
    after that one, or runs with async scheduling off."""
    server = serve(async_sched=path != "serial")
    _talk(server)
    if path == "fallback":
        monkeypatch.setattr(server.one.w.scheduler, "follow_beside", lambda pending: None)
    _raise_after(server, monkeypatch, name, PREFILL)
    server.chat(100)

    with pytest.raises(SystemExit, match="that the other ranks run"):
        server.run(6)
        server.catch_up()

    ran = len(server.one.steps())
    assert server.zero.steps()[:ran] == server.one.steps() and server.zero.steps()[ran][1] == PREFILL


@pytest.mark.parametrize("name", ["pop_ready_rids", "pop_follow_head"])
def test_a_follower_that_raises_while_it_builds_the_chains_next_step_stops(serve, monkeypatch, name):
    server = serve()
    _talk(server)
    _raise_after(server, monkeypatch, name, DECODE)

    with pytest.raises(SystemExit, match="that the other ranks run"):
        server.run(2)
        server.catch_up()


def test_a_follower_stops_at_a_step_that_takes_an_input_it_no_longer_holds(serve, monkeypatch):
    """Rank 0 runs the row, and a decode step has no read check to take it out on every rank."""
    server = serve(async_sched=False)
    _talk(server)
    lockstep, tensors, rt = server.one.w.lockstep, server.one.tensors, server.one.rt
    pop = lockstep.pop_follow_head

    def losing():
        head = pop()
        tensors.force_cleanup_request(rt.get_rid_handle(head.request_ids[0]))
        return head

    monkeypatch.setattr(lockstep, "pop_follow_head", losing)

    with pytest.raises(SystemExit, match="missing on this rank alone"):
        server.run(2)


@pytest.mark.parametrize("read_check", [False, True])
def test_a_follower_stops_at_a_step_of_the_chain_that_takes_an_input_it_no_longer_holds(
    serve, monkeypatch, read_check,
):
    """A step built from the one before it takes in a chat that waited. Its input is gone on the follower alone, which
    stops rather than run the step without the chat, also when the step has a read check that could take it out."""
    server = serve()
    _talk(server)
    if read_check:
        monkeypatch.setattr(server.zero.w.lockstep, "step_reads", lambda node_batch: True)
    lockstep, gone = server.one.w.lockstep, []
    pop = lockstep.pop_ready_rids

    def losing(node, walk, rids, *args, **kwargs):
        popped, head = pop(node, walk, rids, *args, **kwargs), lockstep.follow_head()
        if popped is not None and rids and head.speculative and not gone:
            gone.append(head)
            server.one.tensors.force_cleanup_request(rids[0])
        return popped

    monkeypatch.setattr(lockstep, "pop_ready_rids", losing)
    server.chat(100)

    with pytest.raises(SystemExit, match="that the other ranks run") as stop:
        server.run(12)
        server.catch_up()

    ran = len(server.one.steps())
    assert gone[0].read_check == read_check and gone[0].spec_seq == ran and f"seq {ran} " in str(stop.value)
    assert server.zero.steps()[:ran] == server.one.steps()


def _first_row(batch) -> int:
    return next(iter(batch.request_to_worker_graph))


def _lose_an_input(rank, monkeypatch, rows: int, walk: str = DECODE, pick=_first_row) -> list[str]:
    """``rank`` finds the input of the row ``pick`` names gone as it builds its next step of ``walk`` with ``rows`` rows
    that take their inputs from the store. Returns the row, once it has."""
    lost, services = [], rank.w.pipeline._services

    def losing(real):
        def build(its, batch):
            if its is services and not lost and batch.graph_walk == walk and len(batch) == rows:
                rid = pick(batch)
                if rid is not None:
                    lost.append(rank.rt.get_rid_string(rid))
                    rank.tensors.force_cleanup_request(rid)
            return real(its, batch)
        return build

    for owner in (pipeline_mod, speculation_mod):
        monkeypatch.setattr(owner, "build_executing_batch", losing(owner.build_executing_batch))
    return lost


@pytest.mark.parametrize("rows", [2, 1], ids=["one of two rows", "the only row"])
@pytest.mark.parametrize("at", ["serial", "switch"])
def test_a_row_rank_0_leaves_out_of_a_step_voids_no_later_one(serve, monkeypatch, at, rows):
    """Rank 0 no longer holds an input of a row of the step it builds, so it sends the step without the row, and then a
    step from that one. The follower never heard of the row, so rank 0 can't drop the second step over it: the follower
    runs that one. With no row left there is no step to send."""
    server = serve()
    server.failures_take = 4
    if at == "serial":
        lost = _lose_an_input(server.zero, monkeypatch, rows)
    chats = {server.chat(1) for _ in range(rows)}
    server.run(6)
    if at == "switch":  # back from the prompt, to a decode step built beside it
        assert server.decoding() == chats
        lost = _lose_an_input(server.zero, monkeypatch, rows)
        chats.add(server.chat(100))
    server.run(12)
    server.catch_up()

    assert server.zero.log == server.one.log, "the ranks went on with different steps"
    chats.add(server.chat(1))
    server.run(12)
    assert len(lost) == 1 and server.decoding() == chats - set(lost)
    assert server.zero.log == server.one.log and ("remove", lost[0]) in server.one.pages


@pytest.mark.parametrize("at", ["serial", "switch"])
def test_a_chunk_rank_0_leaves_out_of_a_step_picks_no_graph_for_it(serve, monkeypatch, at):
    """A step holds a short prompt and the first chunk of a long one, whose input rank 0 no longer holds. The step it
    sends is the short prompt alone, which a captured graph serves on the follower. So rank 0 must replay it too, and
    not run eager for the chunk it left out."""
    server = serve()
    server.failures_take = 4
    if at == "switch":
        _talk(server)
    # both arrive before rank 0 builds a step of either
    short, long = server.chat(100), server.chat(900)
    lost = _lose_an_input(
        server.zero, monkeypatch, 2, PREFILL, pick=lambda batch: next(iter(batch.incomplete_node_rids), None),
    )
    server.run(12)
    server.catch_up()

    assert lost == [long] and server.zero.log == server.one.log
    ran = [(walk, rows) for _, walk, rows in server.zero.steps()].index((PREFILL, (short,)))
    graphs = [rank.graphs[ran] for rank in server.ranks]
    assert graphs == [None, None], f"for the short prompt alone, rank 0 asks for graph {graphs[0]}, not {graphs[1]}"
    sent = server.zero._keep[ran]
    assert not sent.chunk_ranges and not sent.incomplete_node_rids, "rank 0 still counts the long prompt's chunk"
    assert short in server.decoding() and long not in server.decoding()


def _cache_prefixes(server, monkeypatch) -> None:
    """Each rank gets a real engine over a real KV cache that keeps prefixes. It measures the prompts, leases what the
    cache holds of them, and runs their steps. The decode steps stay the stub's."""
    monkeypatch.setattr(manager_mod, "KVTransferManager", manager_mod.KVTransferManager)  # ``acc`` replaces it
    for index, rank in enumerate(server.ranks):
        rank.kv, stub, forward = acc._kv_manager(index, prefix_cache=True), rank.w.engine_manager, rank._forward
        real = rank.engine = acc._engine(index, CommGroup.trivial(), rank.kv, True, rank.rt)
        real._chunking.set_policies({(NODE, PREFILL): ChunkingPolicy(walks=(PREFILL,), chunkable=True)})
        for name in (
            "input_sequence_len", "give_back_cached_prefix", "prefix_cache_open", "decide_cached_prefix",
            "adopt_cached_prefix", "drop_cached_prefix", "release_cached_prefix", "page_trails", "check_page_trails",
        ):
            setattr(stub, name, getattr(real, name))

        def add(rid, configs, info, rank=rank, real=real):
            tokens = server.tokens[rank.rt.get_rid_string(rid)]
            real.add_request(rid, {acc.KV: acc._kv_config(list(range(tokens)))})

        def remove(rid, real=real, removed=stub.remove_request):
            return removed(rid) | real.remove_request(rid)

        def run(batch, node_batch, plan_future, real=real, forward=forward):
            if batch.graph_walk == PREFILL:
                real.prepare_inputs(node_batch)
                real.exec(node_batch)
                assert node_batch.admit_error is None and not node_batch.failed_requests
            return forward(batch, node_batch, plan_future)

        stub.add_request, stub.remove_request, rank._forward = add, remove, run


def _held(rank) -> tuple[list[int], dict[str, list[int]]]:
    """How many hold each page of ``rank``'s KV cache, which its evictions go by, and the pages of each chat's lease."""
    leases = {
        rank.rt.get_rid_string(rid): stream.lease.pages()
        for rid, streams in rank.kv._streams.items() for stream in streams.values() if stream.lease is not None
    }
    return rank.kv._arena.owners_of(range(rank.kv._arena.max_num_pages)), leases


@pytest.mark.parametrize("rows", [2, 1], ids=["one of two prompts", "the only prompt"])
@pytest.mark.parametrize("at", ["serial", "switch"])
def test_a_prompt_rank_0_leaves_out_of_a_step_keeps_no_lease(serve, monkeypatch, at, rows):
    """Rank 0 leases what the cache holds of a prompt as it measures it, and a follower as the step reaches it, which a
    prompt that rank 0 left out never does. Held until the request is removed, the lease would keep pages on rank 0
    that the follower evicts."""
    server, leased = serve(), []
    _cache_prefixes(server, monkeypatch)
    server.failures_take = 6
    first = server.chat(200)
    server.run(6)
    if at == "serial":  # its pages stay cached
        server.hang_up(first)
        server.run(6)

    def pick(batch):
        leased.append(server.zero.kv._streams[_first_row(batch)]["main"].lease)
        return _first_row(batch)

    lost = _lose_an_input(server.zero, monkeypatch, rows, PREFILL, pick)
    chats = {server.chat(230 + n) for n in range(rows)}
    while not lost:
        server.run(1)
    server.catch_up()

    assert leased[0].end == 192, "rank 0 leased nothing, so the test shows nothing"
    assert ("remove", lost[0]) not in server.zero.pages + server.one.pages
    zero, one = _held(server.zero), _held(server.one)
    assert zero[1] == one[1] and zero[0] == one[0], f"rank 0 holds the leases {zero[1]}, the follower {one[1]}"

    server.run(12)
    chats.add(server.chat(240))
    server.run(12)
    assert server.decoding() == (chats | {first} if at == "switch" else chats) - set(lost)
    assert ("remove", lost[0]) in server.one.pages and _held(server.zero) == _held(server.one)
    assert server.zero.log == server.one.log


class _Later(StubResource):
    """A resource of every step, admitted after its KV."""

    supports_preplan = True

    def depends_on(self):
        return {acc.KV}


class _Event:
    def __init__(self, device=None):
        pass

    def record(self, stream=None):
        pass


def _throw_a_pre_plan_away(server, monkeypatch, breaks) -> tuple[list[bool], list[int]]:
    """On ``_cache_prefixes``, before any chat. Once the first list returned has an entry, the first row of the next
    decode step fails on both ranks. Each has the step after it pre-planned by then, or does so before it takes the
    verdict, and throws it away. ``breaks``: per rank, the resource, and the call of it for that pre-plan that raises.
    The second list gets the pages free in its KV cache then, rank 0's first."""
    fails, free = [], []
    monkeypatch.setattr(torch, "Event", _Event)  # the CPU has none
    for rank, (key, call) in zip(server.ranks, breaks, strict=True):
        engine, stub, forward = rank.engine, rank.w.engine_manager, rank._forward
        mgmt, thrown = engine._submodules[NODE], []
        engine._resources = mgmt.resources = {acc.KV: rank.kv, "later": _Later()}
        engine._runner = StepRunner(engine._resources, node_resources={NODE: [acc.KV, "later"]})
        engine._runner.pre_plan = lambda step: None  # no captured buffers here to plan into
        mgmt.accelerator_graph_runner = SimpleNamespace(
            declare_inputs_for=lambda lease: [SimpleNamespace(input_seq_len=1)] * lease.bucket.bs,
            step_ids=lambda lease, rids: rids, plan_stream=lambda: None, release=lambda lease, rows: None,
        )

        def declare_step(*args, declare=mgmt.submodule.declare_step, **kwargs):
            step = declare(*args, **kwargs)
            return replace(step, steps={**step.steps, "later": ResourceStep()})

        def lease(batch):
            bs = len(batch.request_ids)
            batch.lease_slot(SlotLease(0, BucketKey(batch.graph_walk, bs, bs)))
            return batch.step_context.slot_lease

        def run(batch, node_batch, plan_future, forward=forward, thrown=thrown):
            outputs = forward(batch, node_batch, plan_future)
            if fails and not thrown and batch.graph_walk == DECODE:
                thrown.append(node_batch.request_ids[0])
                node_batch.register_failure(thrown[0], RuntimeError("boom"))
            return outputs

        def breaking(step, ctx, real=getattr(engine._resources[key], call), kv=rank.kv):
            if not ctx.is_preplan:
                return real(step, ctx)
            free.append(kv._arena.num_free)
            raise ValueError("boom")

        mgmt.submodule.declare_step, stub.reserve_replay_slot, rank._forward = declare_step, lease, run
        stub.can_pre_plan = lambda node, thrown=thrown: bool(thrown)
        stub.pre_plan_for_batch = engine.pre_plan_for_batch
        stub.reset_pre_plan_for_batch = engine.reset_pre_plan_for_batch
        setattr(engine._resources[key], call, breaking)
        rank.w.executor._plan_pool = InlineExecutor()
        rank.w.lockstep._parallel_groups = SimpleNamespace(get_joint_group_for_node=lambda node: None)
    return fails, free


@pytest.mark.parametrize("breaks, stage", [
    pytest.param([(acc.KV, "admit"), ("later", "admit")], "as it was admitted", id="admitting it"),
    pytest.param([(acc.KV, "rollback_admit"), ("later", "rollback_admit")],
                 "as it was planned, or its pre-plan dropped", id="giving back what it took"),
])
def test_ranks_that_raise_at_different_resources_of_a_step_they_pre_plan_and_throw_away_stop(
    serve, monkeypatch, breaks, stage,
):
    """Rank 0 raises before its KV cache takes the pages of the step's rows, the follower at the resource after it. The
    step never runs, as a row of the one before it fails. Nothing would give the follower's pages back or clear the
    rows' in-flight marks, and the other chat would go on with other pages on each rank. Or both admit it, and raise as
    they give the pages back."""
    server = serve()
    _cache_prefixes(server, monkeypatch)
    fails, free = _throw_a_pre_plan_away(server, monkeypatch, breaks)
    chats = {server.chat(4 * acc.PAGE_SIZE), server.chat(5 * acc.PAGE_SIZE)}  # full pages, so the next token takes one
    server.run(6)
    assert server.decoding() == chats and _held(server.zero) == _held(server.one)

    fails.append(True)
    stops = {}
    for _ in range(3):
        for index, rank in enumerate(server.ranks):
            try:
                if index not in stops:
                    rank.run_pass()
            except SystemExit as stop:
                stops[index] = str(stop)

    held = [
        {rank.rt.get_rid_string(rid): (len(its["main"].page_indices), its["main"].step_in_flight)
         for rid, its in rank.kv._streams.items()} for rank in server.ranks
    ]
    assert len(free) >= 2 and (free[0] != free[1] or stage != "as it was admitted"), "the ranks hold the same pages"
    assert stops.keys() == {0, 1}, f"the ranks went on, with these pages and in-flight marks: {held}"
    seq = len(server.zero.steps())
    for stop in stops.values():
        assert f"step seq {seq} raised {stage}, which can leave some of its resources changed" in stop, stops


def test_a_follower_tries_again_until_a_steps_rows_are_ready(serve, monkeypatch):
    """Nothing was popped, so nothing is lost: the step runs once its rows are here."""
    server = serve()
    chats = _talk(server)
    lockstep, tries = server.one.w.lockstep, []
    pop = lockstep.pop_ready_rids

    def late(node, walk, *args, **kwargs):
        tries.append(walk)
        return None if tries.count(PREFILL) in range(1, 5) and walk == PREFILL else pop(node, walk, *args, **kwargs)

    monkeypatch.setattr(lockstep, "pop_ready_rids", late)
    chats.add(server.chat(100))
    server.run(12)

    assert tries.count(PREFILL) == 5 and server.decoding() == chats


@pytest.mark.parametrize("step", ["switched", "chained", "serial"])
def test_a_step_rank_0_sent_to_only_some_of_the_followers_stops_it(serve, step):
    """Rank 0's send to the second follower raises. The first one has the step and will wait in its collectives, and no
    message takes the step back, so rank 0 must not drop it and go on."""
    server = serve(ranks=3, async_sched=step != "serial")
    _talk(server)
    lockstep, sent = server.zero.w.lockstep, []
    send = lockstep._communicator.send

    def sends(worker, msg):
        body = msg.body
        if msg.message_type == WorkerMessageType.SCHEDULE_TP and (
            step == "serial" or (body.beside_seq >= 0 if step == "switched" else body.speculative)
        ):
            if sent:
                raise RuntimeError("Host unreachable")
            sent.append((worker, body.spec_seq))
        send(worker, msg)

    lockstep._communicator = SimpleNamespace(send=sends)
    server.chat(100)

    with pytest.raises(SystemExit, match="dropped lockstep step seq") as stop:
        server.run(6)

    assert [worker for worker, _ in sent] == ["worker_1"] and f"seq {sent[0][1]} " in str(stop.value)


@pytest.mark.parametrize("path", ["beside", "fallback", "serial"])
@pytest.mark.parametrize("seed", range(3))
def test_ranks_stay_together_through_arrivals_hang_ups_errors_and_a_late_follower(serve, monkeypatch, seed, path):
    """Prompts of one or several steps arrive at random and clients hang up at random, often all that are decoding at
    once; some forwards raise, on both ranks alike; and the follower falls behind rank 0 by a random number of
    steps. It runs the same steps whether it takes each switched one beside the last, or never can and falls back to
    taking it after, or runs with async scheduling off. The moves rank 0 sends with a step and the removals it stamps
    with one land between the same two steps on both ranks."""
    server, rng = serve(async_sched=path != "serial"), random.Random(seed)
    if path == "fallback":
        monkeypatch.setattr(server.one.w.scheduler, "follow_beside", lambda pending: None)
    for rank in server.ranks:
        rank.forward_raises = lambda n, rows: n < 200 and random.Random(f"{seed} {n}").random() < 0.03
    waiting, gone = [], set()
    for _ in range(300):
        if rng.random() < 0.4:
            waiting.append(server.chat(rng.randrange(1, 900)))
        if rng.random() < 0.15:
            leaving = server.decoding() - gone if rng.random() < 0.5 else {w for w in waiting if rng.random() < 0.2}
            for wire in sorted(leaving - gone):
                server.hang_up(wire)
            gone |= leaving
        server.run(1, follower=rng.random() < 0.7)
    waiting.append(server.chat(1))
    server.catch_up()
    server.run(250)  # the prompts still queued take one step in three

    assert server.failed() and gone and len(server.zero.steps()) > 300
    assert server.decoding() == set(waiting) - gone - server.failed()
    ran = min(len(rank.pages) for rank in server.ranks)
    assert server.zero.pages[:ran] == server.one.pages[:ran] and any(entry[0] == "remove" for entry in server.one.pages)
    assert server.zero.loops == server.one.loops, "a step ran with other loop counters on one rank"
    assert server.zero.graphs == server.one.graphs and len(set(server.zero.graphs)) == 2
    if path == "fallback":
        assert not any(any(each) for each in server.one.switches().values()), "the follower took a step beside the last"
    if path == "beside":
        # rank 0 builds none beside a step when nothing else is ready yet, and the follower takes each it does build
        early = [rank.switches() for rank in server.ranks]
        assert early[0] == early[1] and all(sum(each) > len(each) // 2 for each in early[0].values())
