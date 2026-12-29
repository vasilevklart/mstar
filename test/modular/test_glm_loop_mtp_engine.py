"""GLM-5.4's MTP serving on CPU, on random fp32 weights through the real engine: the KV pool and the loop's window pool
with their pages, the DSA resource, the draft seeds and the engine's token cut.

A verify step emits what plain decode would, whatever its drafts, so a drafting node's reply is a plain node's token by
token, greedy or drawn (`DrawingSampler`). That holds only while both pools hold what plain decode's would: the entries
of the drafts it keeps, and none of the others. Random weights draft badly, so an oracle stands in for the MTP layer
where a case needs drafts kept."""
from __future__ import annotations

import dataclasses
import functools
import logging
import sys
import threading
import types

import pytest
import torch

from mstar.communication.wire import decode
from mstar.conductor.request_info import FINAL_PREFILL, CurrentForwardPassInfo
from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager
from mstar.engine.resources.kv import manager as kv_mod
from mstar.engine.state import positions, settle, verify
from mstar.graph.base import GraphEdge
from mstar.graph.runtime.base import ColumnarEdgeSpecs
from mstar.model.glm_loop import submodules
from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM
from mstar.model.glm_loop.config import KV, KV_LOOP_SWA, GlmLoopModelConfig
from mstar.model.glm_loop.tests.testing import DrawingSampler, LoopEngine, Media
from mstar.model.multimodal import MediaPads
from mstar.model.submodule_base import chunk_tick_name
from mstar.utils.ipc_format import (
    ConductorMessageType,
    InputSignals,
    NewRequest,
    RemoveRequest,
    WorkerMessage,
    WorkerMessageType,
)


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(rmsnorm=lambda x, w, eps=1e-6: (
        x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype))
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setattr(kv_mod, "KVTransferManager", _StubTransfer)
    # each commit checked against its request's layout and footprint
    monkeypatch.setattr(kv_mod, "_DEBUG_ASSERTS", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(autouse=True)
def _pages_within_footprints(caplog):
    """No request passes the pages its layout reserves in either pool, which a verify step's block must fit too."""
    yield
    # a teardown also reports a request that ended short of its pages, as a cancelled one does
    overruns = [r.getMessage() for r in caplog.get_records("call")
                if "against a footprint" in r.getMessage() and r.levelno >= logging.ERROR]
    assert not overruns, overruns[0]


def _config(k: int, **overrides) -> GlmLoopModelConfig:
    """A window of 16 and 64 picks on pages of 8, so a short reply crosses both."""
    return GlmLoopModelConfig.reduced(mtp_num_draft_tokens=k, **overrides)


def _served(k: int, **overrides) -> GlmLoopModelConfig:
    """GLM-5.4's own window and pick count on the reduced widths."""
    return _config(k, loop_swa_window=128, index_topk=2048, max_seq_len=4096, **overrides)


def _language_model(config: GlmLoopModelConfig) -> GlmLoopForCausalLM:
    """Random weights by name, so a drafting node's stack is a plain node's."""
    lm = GlmLoopForCausalLM(config)
    with torch.no_grad():
        for name, param in lm.named_parameters():
            if param.dim() > 1:
                gen = torch.Generator().manual_seed(sum(map(ord, name)))
                param.copy_(torch.randn(param.shape, generator=gen) * param.shape[-1] ** -0.5)
        for gate in lm.model.loop_damp_gates:
            gate.bias.fill_(1.0)
    return lm


def _engine(config: GlmLoopModelConfig, temperature: float = 0.0, masters: bool = False, **kwargs) -> LoopEngine:
    return LoopEngine(config, None, lm=_language_model(config), sampler=DrawingSampler(temperature, masters), **kwargs)


def _ids(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(seed))


def _steps(engine: LoopEngine) -> int:
    """The decode steps the engine ran."""
    return engine.node.sampler.spec.verify_rows


def _oracle(engine: LoopEngine, replies: dict[int, list[int]], wrong_every: int | dict[int, int]) -> None:
    """Drafts off ``replies``, plain decode's: every ``wrong_every``-th of a step's off by one (0: none), one number
    for all requests or each one's."""
    node = engine.node
    verify, rows = node._verify, []

    def verifying(engine_inputs, input_ids, **tensors):
        rows[:] = engine_inputs.request_ids
        return verify(engine_inputs, input_ids, **tensors)

    def propose(seed, after, ropes):
        k, out = node._drafts, []
        for rid in rows:
            at = engine.greedy.drawn[rid]
            ahead = (replies[rid] + [0] * (at + k))[at:at + k]
            every = wrong_every[rid] if isinstance(wrong_every, dict) else wrong_every
            out.append([(t + 1) % 200 if every and (j + 1) % every == 0 else t for j, t in enumerate(ahead)])
        return torch.tensor(out)

    node._verify, node._propose = verifying, propose


# prompts inside the loop's window, past it, and past the picks
PROMPTS = {1: _ids(9, seed=1), 2: _ids(30, seed=2), 3: _ids(75, seed=3)}
REPLY = 45


@pytest.fixture(scope="module")
def plain() -> dict[float, dict[int, list[int]]]:
    """Plain decode's replies to `PROMPTS`, greedy and drawn. The module's own patches, since a fixture of this scope
    runs before each test's."""
    with pytest.MonkeyPatch.context() as patch:
        fi = types.ModuleType("flashinfer")
        fi.norm = types.SimpleNamespace(rmsnorm=lambda x, w, eps=1e-6: (
            x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype))
        patch.setitem(sys.modules, "flashinfer", fi)
        patch.setattr(kv_mod, "KVTransferManager", _StubTransfer)
        patch.setattr(torch.cuda, "is_available", lambda: False)
        replies = {t: _engine(_config(0), t).generate(PROMPTS, REPLY) for t in (0.0, 1.0)}
    for by_rid in replies.values():
        assert all(len(reply) == REPLY and len(set(reply)) > 5 for reply in by_rid.values()), "a degenerate reply"
    assert replies[0.0] != replies[1.0]
    return replies


# -- the reply ------------------------------------------------------------------------------------

@pytest.mark.parametrize("temperature", [0.0, 1.0], ids=["greedy", "drawn"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_the_reply_is_plain_decodes(plain, k, temperature):
    """A batch whose requests cross the window and the picks while they decode, on the MTP layer's own drafts."""
    engine = _engine(_config(k), temperature)
    assert engine.generate(PROMPTS, REPLY) == plain[temperature]
    pool = engine.engine._resources[KV_LOOP_SWA]._streams
    assert all(pool[rid]["main"].released >= 24 for rid in PROMPTS), "the window's pages were never released"


@pytest.mark.parametrize("wrong_every, per_step", [(0, 4), (2, 2), (1, 1)])
def test_kept_drafts_keep_the_reply(plain, wrong_every, per_step):
    """All drafts right, every second one wrong, every one wrong: the same reply, in the steps the kept drafts allow."""
    engine = _engine(_config(3))
    _oracle(engine, plain[0.0], wrong_every)
    assert engine.generate(PROMPTS, REPLY) == plain[0.0]
    assert _steps(engine) == len(PROMPTS) * -(-(REPLY - 1) // per_step)
    # Both pools hold the tokens run so far, all but the reply's last, with the last block's rejected entries, which the
    # next admit takes back.
    for rid, ids in PROMPTS.items():
        kv, window = (engine.engine._resources[pool]._streams[rid]["main"] for pool in (KV, KV_LOOP_SWA))
        assert kv.stored_len == window.stored_len + window.released
        assert 0 <= kv.stored_len - (len(ids) + REPLY - 1) <= 3


@pytest.mark.parametrize("k, prompt", [(1, 120), (3, 120), (2, 2036), (3, 2300)])
def test_the_served_window_and_picks(k, prompt):
    """GLM-5.4's window of 128 and 2048 picks on 128-token pages: a reply that crosses each, and one past both."""
    ids, pages = {1: _ids(prompt, seed=prompt)}, {"page_size": 128, "max_num_pages": 64}
    want = _engine(_served(0), **pages).generate(ids, 24)
    engine = _engine(_served(k), **pages)
    _oracle(engine, want, wrong_every=2)
    assert engine.generate(ids, 24) == want
    own = _engine(_served(k), **pages)
    assert own.generate(ids, 24) == want


@torch.no_grad()
def test_a_draft_attends_what_its_row_of_the_block_does(monkeypatch):
    """A draft pass runs the MTP layer at one row of the block. Past the picks it picks over the keys of the rows before
    it in the block and of the steps before, as the pass over the whole block does, so both give that row one output. No
    row of a verify step then attends densely, which would have every captured step plan that too."""
    engine, dense, gaps = _engine(_config(3)), [], []
    node, lm = engine.node, engine.lm
    run = FlashInferMLAManager.run
    monkeypatch.setattr(FlashInferMLAManager, "run", lambda self, *args, **kwargs: (
        dense.append(self) if type(self) is FlashInferMLAManager else None) or run(self, *args, **kwargs))

    def verify_step(engine_inputs, input_ids, **tensors):
        n, block = input_ids.shape[0], 4
        at = positions(node.kv)[:n * block]
        after, ropes = at + 1, lm.model.rotary_emb(at + 1)
        ids = torch.randint(1, 200, (n, block))
        ids[:, 0] = input_ids
        hidden, embeds = lm(lm.embed(ids.view(-1)), position_ids=at), lm.embed(ids.roll(-1, 1).view(-1))
        rows, by_row = {}, lambda x: x.view(n, block, -1).unbind(1)
        given = zip(*(by_row(x) for x in (embeds, hidden, after, *ropes[:2])), strict=True)
        drafts = [lm.mtp.forward_block_row(e, h, p[:, 0], (cos, sin), row, block, rows)
                  for row, (e, h, p, cos, sin) in enumerate(given)]
        tokens, accepted = verify(node.sampler, lm.logits(hidden), ids[:, 1:])
        settle(node.kv_loop_swa, accepted + 1)
        settle(node.kv, accepted + 1)
        whole = lm.mtp(embeds, hidden, after, ropes).view(n, block, -1)
        gaps.append(float((torch.stack(drafts, 1) - whole).abs().max() / whole.abs().max()))
        node._seed(whole[torch.arange(n), accepted])
        return tokens, accepted

    node._verify = verify_step
    prompts = {1: _ids(70, seed=1), 2: _ids(90, seed=2)}
    engine.generate(prompts, 1)
    dense.clear()
    engine.generate({rid + 2: ids for rid, ids in prompts.items()}, 12)
    assert len(gaps) >= 10 and max(gaps) < 1e-5, gaps
    assert not dense


# -- a step ahead of the last one's counts --------------------------------------------------------

@pytest.mark.parametrize("temperature", [0.0, 1.0], ids=["greedy", "drawn"])
@pytest.mark.parametrize("k", [1, 3])
def test_steps_built_before_the_last_run_is_read_keep_the_reply(plain, k, temperature):
    """The worker's order under async scheduling: a row's anchor comes off the sampler, its pools' corrections apply at
    the next admit, and a row whose reply ended runs once more. The window and the picks are crossed on the way."""
    engine = _engine(_config(k), temperature, masters=True)
    assert engine.generate(PROMPTS, REPLY, ahead=True) == plain[temperature]
    pool = engine.engine._resources[KV_LOOP_SWA]._streams
    assert all(pool[rid]["main"].released >= 24 for rid in PROMPTS), "the window's pages were never released"


@pytest.mark.parametrize("wrong_every", [0, 2])
@pytest.mark.parametrize("budgets", [(45, 45, 45), (3, 20, 11)], ids=["together", "apart"])
def test_kept_drafts_ahead_of_their_counts_keep_the_reply(plain, wrong_every, budgets):
    """Blocks kept whole or in part, with rows that end at different steps: each ended row's extra step leaves the
    others as they were."""
    engine = _engine(_config(3), masters=True)
    _oracle(engine, plain[0.0], wrong_every)
    budget = dict(zip(PROMPTS, budgets, strict=True))
    want = {rid: reply[:budget[rid]] for rid, reply in plain[0.0].items()}
    assert engine.generate(PROMPTS, budget, ahead=True) == want


@pytest.mark.parametrize("wrong_every", [None, 0, 2], ids=["own drafts", "kept", "kept in part"])
@pytest.mark.parametrize("temperature", [0.0, 1.0], ids=["greedy", "drawn"])
@pytest.mark.parametrize("k", [1, 3])
def test_a_prompt_read_between_steps_ahead_keeps_every_reply(plain, k, temperature, wrong_every):
    """With MTP a prompt's chunks are steps of their own between verify steps, each run while the last verify step's
    counts are unread, so its admit is where both pools take back the drafts that one dropped. The prompt passes the
    window and the picks, then its reply joins the others'."""
    engine = _engine(_config(k), temperature, masters=True)
    if wrong_every is not None:
        _oracle(engine, plain[temperature], wrong_every)
    replies = engine.generate({1: PROMPTS[1], 2: PROMPTS[2]}, REPLY, ahead=True, arriving={3: PROMPTS[3]}, chunk=20)
    assert replies == plain[temperature]


def test_a_step_ahead_that_skips_the_corrections_is_told_apart(plain, monkeypatch, caplog):
    """The admit that applies them is what keeps the reply: with none, the next block lands past the rejected drafts."""
    monkeypatch.setattr(kv_mod, "_DEBUG_ASSERTS", False)
    monkeypatch.setattr(kv_mod.KVManager, "defer_correct_len", lambda self, correction: None)
    assert _engine(_config(3), masters=True).generate(PROMPTS, REPLY, ahead=True) != plain[0.0]
    caplog.clear()    # entries nobody took back pass the footprint too


# -- through the worker ---------------------------------------------------------------------------

class _ServedLoop:
    """A node of `_engine` under a real ``Worker`` on one CPU rank: its loop, scheduler, speculation, GPU thread, graph
    runtime and sockets. This plays the conductor, which opens a request on its prompt and then sends it on to decode,
    and reads the client's frames.

    Each verify forward waits for `go`, which the test calls once the pass that launched it has returned. So a step runs
    only after the one before it was postprocessed with it already launched, the order a GPU's queue gives."""

    WALKS = ("prefill", "decode")    # by worker graph id

    def __init__(self, engine: LoopEngine, home, monkeypatch):
        from mstar_rust import ZmqCommunicator

        from mstar.communication.communicator import CommProtocol
        from mstar.distributed.base import ShardingConfig
        from mstar.distributed.communication import WorkerParallelGroups
        from mstar.model.base import WorkerGraph
        from mstar.worker import worker as worker_mod
        from mstar.worker.engine_manager import EngineManager

        self.loop, self.permits, self.permitted = engine, threading.Semaphore(0), None
        self.client, self.conductor = (ZmqCommunicator(name, str(home)) for name in ("api_server", "conductor"))
        # each request's first token once its prompt has run, and the requests whose reply has ended
        self.first: dict[str, int] = {}
        self.done: set[str] = set()
        # those the worker failed, each with its error
        self.failed: dict[str, str] = {}
        self.infos: dict[str, CurrentForwardPassInfo] = {}
        # verify steps launched, and those of them launched while the one before ran
        self.steps = self.ahead = 0
        monkeypatch.setenv("MSTAR_SHM_ARENA_SEGMENT_MB", "1")
        monkeypatch.setattr(worker_mod.EngineManager, "build", lambda *args, **kwargs: EngineManager(
            engine=engine.engine, node_names={"LLM"}))
        monkeypatch.setattr(worker_mod, "create_tensor_communication_manager", functools.partial(
            worker_mod.create_tensor_communication_manager, shm_dir=str(home)))
        sections, ids = engine.model.get_graph_walk_graphs(), range(len(self.WALKS))
        self.worker = worker_mod.Worker(
            worker_id="w0", worker_ids=["w0"], model=engine.model, my_worker_graphs=[
                WorkerGraph(section=sections[walk], graph_walks={walk}, ranks=[0], worker_graph_id=i)
                for i, walk in enumerate(self.WALKS)],
            model_config={"rebuild_host_mb": 0},
            all_worker_graph_ids_to_graph_walks={i: {walk} for i, walk in enumerate(self.WALKS)},
            all_worker_graph_ids_to_nodes={i: {"LLM"} for i in ids},
            all_worker_graph_ids_to_dyn_loops={0: set(), 1: {"decode_loop"}},
            sharding_config=ShardingConfig(groups=[], tp_enabled_nodes=set(), shard_dim={}),
            parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0), socket_path_prefix=str(home),
            tensor_comm_protocol=CommProtocol.SHM, device=torch.device("cpu"),
        )
        self.pipeline, self.runtime = self.worker.pipeline, self.worker._graph_runtime
        self.pipeline._handle_error = self._raise
        verify = engine.node._verify

        def waiting(*args, **kwargs):
            assert self.permits.acquire(timeout=60), "the pass that launched this step never returned"
            return verify(*args, **kwargs)

        engine.node._verify = waiting
        self.worker.executor.start()

    @staticmethod
    def _raise(error, *args):
        raise error

    def close(self) -> None:
        self.permits.release(100)
        for pool in (self.worker.executor._gpu_pool, self.worker.executor._plan_pool):
            pool.shutdown()
        self.worker.tensor_manager.close()

    def _deliver(self, kind: str, body) -> None:
        self.worker.ingest._dispatch([WorkerMessage(WorkerMessageType[kind], body)])

    def open(self, name: str, ids: torch.Tensor, budget: int) -> int:
        """Admit a request on its prompt; its handle."""
        configs = self.loop._request(ids, None, budget)
        configs[submodules.SAMPLER] = dataclasses.replace(configs[submodules.SAMPLER], ignore_eos=True)
        configs[submodules.SAMPLER].apply_conductor_config(seed=0)
        self.infos[name] = CurrentForwardPassInfo(
            request_id=name, graph_walk="prefill", fwd_index=0, random_seed=0, max_tokens=budget,
            resource_configs=configs, step_metadata={FINAL_PREFILL: True})
        self._deliver("NEW_REQUEST", NewRequest(
            request_id=name, partition_worker_graph_ids=[0, 1], worker_graph_to_workers={0: ["w0"], 1: ["w0"]},
            initial_inputs=[], request_info=dataclasses.replace(self.infos[name]),
            loop_caps=self.loop.model.get_loop_caps(max_output_tokens=budget),
        ))
        rid = self.runtime.get_rid_handle(name)
        stored = self.worker.tensor_manager.store_and_return_tensor_info(rid, {"text_inputs": [ids]})
        prompt = ColumnarEdgeSpecs.empty()
        prompt.add(rid, "text_inputs", [stored["text_inputs"][0].uuid], False, next_node="LLM")
        prompt.add(rid, chunk_tick_name("LLM", "prefill"), [], False, next_node="LLM")
        self.runtime.ingest_inputs_batch(prompt)
        return rid

    def cancel(self, name: str) -> None:
        self._deliver("REMOVE_REQUEST", RemoveRequest(request_id=name))

    def turn(self) -> dict[int, int]:
        """One pass of the loop. The rows of the verify step it leaves running, if it does."""
        before = self.pipeline.pending
        self.pipeline._pass()
        # a prompt's own report comes with its first token; a decode loop's ends the reply
        while (frame := self.conductor.recv_timeout(50 if self.infos.keys() - self.first else 0)) is not None:
            message = decode(frame)
            if message.message_type is ConductorMessageType.FAIL_REQUESTS:
                self.failed |= message.body.errors
                for name in message.body.errors:
                    self.cancel(name)
                continue
            assert message.message_type is ConductorMessageType.WORKER_GRAPHS_DONE, message
            name, kept = message.body.request_id, message.body.persist_signals.get("new_token")
            if kept is None:
                self.done.add(name)
                continue
            self.first[name] = int(self.worker.tensor_manager.get_tensor(kept[0].uuid))
            self._deliver("INPUT_SIGNALS", InputSignals(
                request_id=name, inputs=[GraphEdge(next_node="LLM", name="text_inputs", tensor_info=kept)],
                request_info=dataclasses.replace(
                    self.infos[name], graph_walk="decode", fwd_index=1, step_metadata={}),
            ))
        step = self.pipeline.pending
        if step is None or step.graph_walk != "decode":
            return {}
        if step is not before:
            assert not step.future.done(), "it ran before the last one was postprocessed"
            self.steps += 1
            self.ahead += step is self.pipeline._spec_pending
        return step.batch.request_to_worker_graph

    def go(self) -> None:
        """Let the verify step that is running finish."""
        step = self.pipeline.pending
        if step is not None and step.graph_walk == "decode" and step is not self.permitted:
            self.permitted = step
            self.permits.release()

    def until(self, reached) -> None:
        for _ in range(200):
            if reached():
                return
            self.turn()
            self.go()
        raise AssertionError(f"still waiting after 200 passes: first tokens {self.first}, done {self.done}")

    def replies(self) -> dict[str, list[int]]:
        """What the client got of each request."""
        got = {name: [token] for name, token in self.first.items()}
        while (frame := self.client.recv_timeout(200)) is not None:
            message = decode(frame)
            if message.message_type == "result_tensors":
                # a prompt's first token, which its walk also keeps for the decode one
                assert message.body.graph_edge.name == "new_token", "a verify step stored its runs"
                continue
            for name, value in zip(message.body.request_ids, message.body.values, strict=True):
                got[name].append(value)
        return got


def test_the_worker_keeps_every_reply_through_a_cancel_under_a_running_step(plain, tmp_path_factory, monkeypatch):
    """Three requests whose blocks keep 4, 2 and 3 tokens a step. The third is cancelled while a step runs its row, and
    its handle goes to a fourth, whose blocks keep 1. Every step is launched before the last one's runs are read, so a
    row may run once past its reply's end, and the cancelled row's pages go back only after the step that holds them."""
    pytest.importorskip("mstar_rust")
    engine = _engine(_config(3), masters=True)
    replies, wrong_every = {}, {}
    _oracle(engine, replies, wrong_every)
    served = _ServedLoop(engine, tmp_path_factory.mktemp("w"), monkeypatch)
    pools = [engine.engine._resources[pool]._arena for pool in (KV, KV_LOOP_SWA)]
    free = [pool.num_free for pool in pools]

    def opened(name, prompt, wrong, budget=REPLY):
        rid = served.open(name, PROMPTS[prompt], budget)
        replies[rid], wrong_every[rid] = plain[0.0][prompt], wrong
        return rid

    try:
        for name, prompt, wrong in (("whole", 1, 0), ("half", 2, 2)):
            opened(name, prompt, wrong)
        gone = opened("cancelled", 3, 3)
        served.until(lambda: len(served.first) == 3)
        served.until(lambda: served.steps >= 6)

        assert gone in served.turn()
        served.cancel("cancelled")
        served.go()
        assert gone not in served.turn(), "the next step was built with its row"
        assert served.runtime.get_rid_handle("cancelled") == gone, "torn down before the step that ran its row ended"
        served.go()
        served.turn()
        assert served.runtime.get_rid_handle("cancelled") is None
        served.go()

        assert opened("next", 1, 1, budget=20) == gone, "the test is of a handle's second request"
        served.until(lambda: served.done == {"whole", "half", "next"})
        got = served.replies()
        for name in ("whole", "half", "next"):
            served.cancel(name)
        served.until(lambda: served.pipeline.pending is None and not served.runtime.get_rid_handle("next"))
    finally:
        served.close()
    want = plain[0.0]
    cut = got.pop("cancelled")
    assert got == {"whole": want[1], "half": want[2], "next": want[1][:20]}
    assert 6 < len(cut) < REPLY and cut == want[3][:len(cut)]
    assert (engine.node.sampler.spec.accepted_hist > 0).all(), "a count no row had"
    assert served.ahead > served.steps // 2, "steps weren't launched ahead"
    assert [pool.num_free for pool in pools] == free, "a request's pages never came back"


def test_a_fault_between_the_settles_and_the_mtp_layer_ends_its_rows_alone(plain, tmp_path_factory, monkeypatch):
    """A verify step settles both pools before its MTP layer runs, so where that layer raises, the counts are written
    and no commit takes them up. The step's rows fail and give their pages back. Two requests that come after, on their
    handles, their pages and the same count tables, reply as plain decode does."""
    pytest.importorskip("mstar_rust")
    engine = _engine(_config(3), masters=True)
    replies, wrong_every = {}, {}
    _oracle(engine, replies, wrong_every)
    served = _ServedLoop(engine, tmp_path_factory.mktemp("w"), monkeypatch)
    pools = [engine.engine._resources[pool]._arena for pool in (KV, KV_LOOP_SWA)]
    free = [pool.num_free for pool in pools]
    runs = [engine.node.kv.verify, engine.node.kv_loop_swa.verify]
    forward, armed, at_fault = engine.lm.mtp.forward, [], []

    def failing(*args, **kwargs):
        if armed:
            armed.clear()
            at_fault.extend((run._settled, run.commits) for run in runs)
            raise RuntimeError("the MTP layer broke")
        return forward(*args, **kwargs)

    engine.lm.mtp.forward = failing

    def opened(names):
        """Each name's request, on the prompt of its number, every second draft of its blocks wrong."""
        rids = {name: served.open(name, PROMPTS[prompt], REPLY) for name, prompt in names.items()}
        replies.update({rids[name]: plain[0.0][prompt] for name, prompt in names.items()})
        wrong_every.update(dict.fromkeys(rids.values(), 2))
        return rids

    try:
        lost = opened({"lost": 1, "lost too": 3})
        served.until(lambda: len(served.first) == 2)
        served.until(lambda: served.steps >= 6)
        armed.append(True)
        served.until(lambda: served.failed.keys() == lost.keys())
        served.until(lambda: not any(map(served.runtime.get_rid_handle, lost)))
        assert [settled for settled, _ in at_fault] == [True, True], "the step had yet to settle"
        assert [run.commits for run in runs] == [commits for _, commits in at_fault], "it committed all the same"
        assert [pool.num_free for pool in pools] == free, "a failed request's pages never came back"

        after = opened({"next": 2, "next too": 1})
        assert set(after.values()) == set(lost.values()), "the test is of two handles' second requests"
        served.until(lambda: served.done == after.keys())
        got = served.replies()
        for name in after:
            served.cancel(name)
        served.until(lambda: served.pipeline.pending is None and not any(map(served.runtime.get_rid_handle, after)))
    finally:
        served.close()
    want = plain[0.0]
    for name, prompt in (("lost", 1), ("lost too", 3)):
        cut = got.pop(name)
        assert 6 < len(cut) < REPLY and cut == want[prompt][:len(cut)]
    assert got == {"next": want[2], "next too": want[1]}
    assert engine.node.sampler.spec.accepted_hist[1] > 0, "no block was kept in part"
    assert [pool.num_free for pool in pools] == free


# -- what a step leaves ---------------------------------------------------------------------------

def _close(a: tuple[torch.Tensor, int], b: tuple[torch.Tensor, int]) -> bool:
    return float((a[0] - b[0]).norm() / b[0].norm()) < 1e-4 and a[1] == b[1]


@pytest.mark.parametrize("wrong_every", [0, 2])
def test_a_verify_step_leaves_what_a_prompt_of_the_same_tokens_does(plain, wrong_every):
    """The seed is the MTP layer's output at the last kept entry, over the MTP layer's latents and index keys, the
    stack's, and the window's. A prompt of the same tokens writes all of them afresh and has to leave the same seed."""
    engine = _engine(_config(3))
    _oracle(engine, plain[0.0], wrong_every)
    # whole runs of 4 or 2 tokens after the first, so no cut leaves a seed past the reply
    reply = engine.generate(PROMPTS, 41)
    for rid, ids in PROMPTS.items():
        whole = torch.cat([ids, torch.tensor(reply[rid][:-1])])
        fresh = _engine(_config(3))
        assert fresh.generate({rid: whole}, 1)[rid] == reply[rid][-1:]
        assert _close(engine.seed(rid), fresh.seed(rid)), rid


@pytest.mark.parametrize("chunk", [7, 37, 64])
def test_a_chunked_prompt_leaves_the_whole_ones_seed(plain, chunk):
    """Each chunk's last row pairs with the next chunk's first token, not with the token its step samples."""
    ids = {3: PROMPTS[3]}
    whole, cut = _engine(_config(2)), _engine(_config(2))
    whole.generate(ids, 1)
    cut.generate(ids, 1, chunk=chunk)
    assert _close(cut.seed(3), whole.seed(3))
    cut = _engine(_config(2))
    assert cut.generate(ids, REPLY, chunk=chunk)[3] == plain[0.0][3]


def test_a_chunk_that_pairs_with_its_own_sample_is_told_apart(monkeypatch):
    ids = {3: PROMPTS[3]}
    whole, cut = _engine(_config(2)), _engine(_config(2))
    whole.generate(ids, 1)
    split = cut.node.split_inputs

    def forgetting(*args):
        row = split(*args)
        row.kwargs = {}
        return row

    monkeypatch.setattr(cut.node, "split_inputs", forgetting)
    cut.generate(ids, 1, chunk=37)
    assert not _close(cut.seed(3), whole.seed(3))


def test_the_prompt_step_a_node_serves_prunes_no_row_under_mtp():
    """Without MTP the last layer's FFN runs on the sampled rows alone, which leaves the reply as it is. The MTP layer
    reads every row's output, so with it none is dropped."""
    pruned, whole = _engine(_config(0), prune=True), _engine(_config(0))
    ffn = []
    pruned.lm.model.layers[-1].mlp.register_forward_hook(lambda module, args, out: ffn.append(len(args[0])))
    assert pruned.generate(PROMPTS, 12) == whole.generate(PROMPTS, 12)
    assert ffn == [len(PROMPTS)] * 12
    assert not _engine(_config(1), prune=True).node.prune_prompt_rows
    assert not _engine(_config(0, kernels="reference"), prune=True).node.prune_prompt_rows


# -- images ---------------------------------------------------------------------------------------

def _media() -> tuple[torch.Tensor, Media]:
    """Text, an 8x12 patch image (24 tokens over 6 positions), text, a 12x8 one, and text."""
    words, layout = _ids(40, seed=9).tolist(), {"offset": [], "tokens": [], "grid": [], "output": []}
    ids = words[:5]
    for grid, tail in (((1, 8, 12), words[5:16]), ((1, 12, 8), words[16:])):
        layout["offset"].append(len(ids))
        layout["tokens"].append(24)
        layout["grid"].append(grid)
        layout["output"].append("vision_embeds")
        ids = [*ids, *[240] * 24, *tail]
    MediaPads(torch.tensor(ids), *(layout[name] for name in ("offset", "tokens", "output", "grid")))
    return torch.tensor(ids), Media(layout, torch.randn(48, 128, generator=torch.Generator().manual_seed(4)))


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("chunk", [None, 11, 17])
def test_an_image_prompts_reply_is_plain_decodes(k, chunk):
    """Whole, and in chunks that end inside an image, before one and after one."""
    ids, media = _media()
    want = _engine(_config(0), vision=True).generate({1: ids}, 30, media={1: media})
    whole = _engine(_config(k), vision=True)
    whole.generate({1: ids}, 1, media={1: media})
    cut = _engine(_config(k), vision=True)
    cut.generate({1: ids}, 1, chunk=chunk, media={1: media})
    assert _close(cut.seed(1), whole.seed(1))
    engine = _engine(_config(k), vision=True)
    _oracle(engine, want, wrong_every=2)
    assert engine.generate({1: ids}, 30, chunk=chunk, media={1: media}) == want


def test_a_media_prompts_mtp_rows_read_the_next_tokens_embedding_and_position():
    """Row p pairs the stack's output at p with token p + 1, whole or cut: the tower's row where that is an image's, at
    its own place in the grid, and one past the prompt for the token the step samples."""
    ids, media = _media()
    layout = media.layout
    for chunk in (None, 11):
        engine = _engine(_config(1), vision=True)
        seen = []
        forward = engine.lm.mtp.forward

        def recording(embeds, hidden, position_ids, ropes, keep=None, seen=seen, forward=forward):
            seen.append((embeds.clone(), position_ids.clone()))
            return forward(embeds, hidden, position_ids, ropes, keep=keep)

        engine.lm.mtp.forward = recording
        (token,) = engine.generate({1: ids}, 1, chunk=chunk, media={1: media})[1]
        embeds, places = torch.cat([e for e, _ in seen]), torch.cat([p for _, p in seen], dim=1)
        want = engine.lm.embed(torch.cat([ids, torch.tensor([token])]))
        for i, at in enumerate(layout["offset"]):
            want[at:at + 24] = media.embeds[24 * i:24 * (i + 1)]
        assert torch.equal(embeds, want[1:]), chunk
        at, advance = engine.node.prompt_positions(0, layout, len(ids))
        assert torch.equal(places, torch.cat([at[:, 1:], torch.full((3, 1), advance)], dim=1).to(places)), chunk


# -- the end of a reply ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("budget", [1, 2, 3, 11])
def test_a_reply_ends_at_its_budget(plain, k, budget):
    """Whatever a block holds past it: the drafts are all right, so each step would emit k + 1."""
    engine = _engine(_config(k))
    _oracle(engine, plain[0.0], wrong_every=0)
    assert engine.generate(PROMPTS, budget) == {rid: reply[:budget] for rid, reply in plain[0.0].items()}


def test_a_reply_ends_at_its_stop_token(plain):
    """The stop lands inside a block of kept drafts, and the block's tokens past it are cut."""
    reply = plain[0.0][2]
    at = next(i for i in range(6, REPLY) if reply[i] not in reply[:i])
    config = _config(3, eos_token_ids=(reply[at],))
    engine = _engine(config)
    _oracle(engine, plain[0.0], wrong_every=0)
    assert engine.generate({2: PROMPTS[2]}, REPLY, ignore_eos=False) == {2: reply[:at + 1]}
    unstopped = _engine(config)
    assert unstopped.generate({2: PROMPTS[2]}, REPLY) == {2: reply}


# -- what the tests tell apart --------------------------------------------------------------------

def _settling(monkeypatch, replace) -> None:
    """Settle the loop's window pool with ``replace(settle, handle, kept)``."""
    settle = submodules.settle

    def patched(handle, kept):
        if handle.array.name == KV_LOOP_SWA:
            replace(settle, handle, kept)
        else:
            settle(handle, kept)

    monkeypatch.setattr(submodules, "settle", patched)


def test_a_verify_step_that_never_settles_the_loops_pool_is_refused(monkeypatch):
    _settling(monkeypatch, lambda settle, handle, kept: None)
    with pytest.raises(ValueError, match="'kv_loop_swa': a verify step ends with no settle"):
        _engine(_config(3)).generate(PROMPTS, REPLY)


def test_rejected_drafts_left_in_the_loops_pool_change_the_reply(plain, monkeypatch):
    """The window pool keeps each block whole: the second pass then attends latents of tokens nobody emitted. The pool's
    debug checks, which refuse the entries past the request's layout, are off as in a deployment."""
    monkeypatch.setattr(kv_mod, "_DEBUG_ASSERTS", False)
    _settling(monkeypatch, lambda settle, handle, kept: settle(handle, torch.full_like(kept, 4)))
    assert _engine(_config(3)).generate(PROMPTS, REPLY) != plain[0.0]
