"""The external node's submodule and what a worker builds for it (``mstar.integrations.external.submodule`` and
``serving``), against a fake OpenAI-compatible endpoint on loopback, with no network.

Covers reading the node's walks off a decoder's graph (the prompt walk, the reply loop, a chunk loop around the
prompt walk), refusing walks that feed it or take from it another node's tensors, the request's sampler settings
as the endpoint takes them, the spec swap, and one request stepped through prepare, declare, the real
``StepRunner``, forward and the stop check: the prompt step emits the first token and the last token ends the loop.
"""
from __future__ import annotations

import time

import pytest

pytest.importorskip("aiohttp")
import torch  # noqa: E402
from external_endpoint import DONE, FakeEndpoint, _event  # noqa: E402

from mstar.conductor.request_info import CurrentForwardPassInfo  # noqa: E402
from mstar.engine.resources import StepContext, StepRunner  # noqa: E402
from mstar.engine.state.contract import SampleSettings  # noqa: E402
from mstar.integrations.external.config import ExternalConfigError, ExternalEndpoint  # noqa: E402
from mstar.integrations.external.resource import ExternalStream, ExternalStreamSpec, StreamStarted  # noqa: E402
from mstar.integrations.external.serving import external_serving  # noqa: E402
from mstar.integrations.external.submodule import (  # noqa: E402
    LAST_TOKEN,
    ExternalSubmodule,
    external_walks,
    refused_settings,
    sampling_settings,
)
from mstar.model.base import _wrap_node_in_loop  # noqa: E402
from mstar.model.multimodal import media_walks, vision_encoder  # noqa: E402
from mstar.model.submodule_base import (  # noqa: E402
    END_PARTITION,
    ChunkingPolicy,
    HostRows,
    ModelInputsFromEngine,
    chunk_loop_name,
)

pytestmark = pytest.mark.timeout(60)

NODE = "LLM"


class _Graphs:
    """The part of a model ``external_walks`` reads."""

    def __init__(self, walks):
        self.walks = walks

    def get_graph_walk_graphs(self):
        return self.walks


def _info(rid, walk, sampler=None, max_tokens=16):
    return CurrentForwardPassInfo(
        request_id=str(rid), graph_walk=walk, fwd_index=0, random_seed=1234, max_tokens=max_tokens,
        resource_configs={"sampler": sampler or SampleSettings(temperature=0.0)},
    )


# --- the node's walks --------------------------------------------------------------------------------------------


def test_a_text_decoders_walks():
    walks = external_walks(_Graphs(media_walks(64)), NODE)
    assert set(walks) == {"prefill_text", "decode"}
    prompt, reply = walks["prefill_text"], walks["decode"]
    assert (prompt.prompt, prompt.loop, prompt.token_input) == (True, None, "text_inputs")
    assert prompt.outputs == ("new_token",)
    assert (reply.prompt, reply.loop, reply.token_input) == (False, "decode_loop", "text_inputs")
    assert reply.outputs == ("text_inputs", "text_inputs"), "the loop-back edge and the client's"


def test_a_chunk_loop_around_the_prompt_walk_is_still_the_prompt_walk():
    graphs = media_walks(64)
    graphs["prefill_text"] = _wrap_node_in_loop(
        graphs["prefill_text"], NODE, "prefill_text", ChunkingPolicy(walks=("prefill_text",), chunkable=True),
    )
    assert chunk_loop_name(NODE, "prefill_text") in graphs["prefill_text"].get_loops()
    prompt = external_walks(_Graphs(graphs), NODE)["prefill_text"]
    assert prompt.prompt and prompt.loop is None and prompt.outputs == ("new_token",), "the chunk tick is no token"


def test_a_walk_that_feeds_the_node_another_nodes_tensors_is_refused():
    with pytest.raises(ExternalConfigError, match="vision_embeds.*vision_encoder"):
        external_walks(_Graphs(media_walks(64, (vision_encoder(),))), NODE)


# --- settings ----------------------------------------------------------------------------------------------------


def test_sampler_settings_as_the_endpoint_takes_them():
    plain = sampling_settings(_info(1, "prefill_text", SampleSettings(temperature=0.7, top_p=0.9)))
    assert (plain.max_tokens, plain.temperature, plain.top_p, plain.seed, plain.extra) == (16, 0.7, 0.9, 1234, ())
    tuned = sampling_settings(_info(1, "prefill_text", SampleSettings(top_k=20, repetition_penalty=1.1)))
    assert dict(tuned.extra) == {"top_k": 20, "repetition_penalty": 1.1}, "vLLM's names, only what is turned on"
    assert refused_settings(_info(1, "prefill_text")) is None
    assert "log-probs" in refused_settings(_info(1, "prefill_text", SampleSettings(return_logprobs=True)))


def test_a_refused_setting_fails_the_request_at_ingest():
    submodule = ExternalSubmodule(NODE, "external_stream", external_walks(_Graphs(media_walks(64)), NODE))
    with pytest.raises(ValueError, match="repetition_window"):
        submodule.on_request_added(1, _info(1, "prefill_text", SampleSettings(repetition_window=64)))


# --- the swap ----------------------------------------------------------------------------------------------------


class _Spec:
    def __init__(self, key, nodes, deps=()):
        self.resource_key, self.nodes, self._deps = key, set(nodes), set(deps)

    def depends_on(self):
        return self._deps


def test_the_swap_drops_the_nodes_declared_state_and_adds_one_stream_per_endpoint():
    endpoint = ExternalEndpoint(base_url="http://127.0.0.1:1/v1", model="m")
    specs = [_Spec("kv", {NODE}), _Spec("attn", {NODE}, {"kv"}), _Spec("vision_attn", {"vision_encoder"})]
    submodules, built = external_serving(_Graphs(media_walks(64)), {NODE: endpoint}, {NODE}, specs)
    assert set(submodules) == {NODE} and submodules[NODE].holds_model_state is False
    assert [s.resource_key for s in built] == ["vision_attn", "external_stream"]
    assert isinstance(built[-1], ExternalStreamSpec) and built[-1].nodes == {NODE}
    assert external_serving(_Graphs(media_walks(64)), {NODE: endpoint}, {"vision_encoder"}, specs) == ({}, specs)


# --- one request through the submodule ---------------------------------------------------------------------------


def test_one_request_through_prepare_declare_the_runner_forward_and_the_stop_check():
    server = FakeEndpoint(lambda attempt, body: [
        _event("a", ids=[7]), _event("b", ids=[8]), _event("", finish="stop"), DONE,
    ])
    resource = ExternalStream.build(
        ExternalStreamSpec("external_stream", {NODE}, ExternalEndpoint(base_url=server.base_url, model="m")), None,
    )
    try:
        submodule = ExternalSubmodule(NODE, "external_stream", external_walks(_Graphs(media_walks(64)), NODE))
        runner = StepRunner({"external_stream": resource}, node_resources={NODE: ["external_stream"]})
        rid = 3

        def run(walk, tensors):
            info = _info(rid, walk)
            row = submodule.prepare_inputs(walk, info, tensors)
            step = submodule.declare_step(walk, [rid], [row], per_request_info={rid: info})
            step.set_ctx(StepContext(request_ids=[rid], graph_walk=walk, slot=0, capture=False))
            outcome = runner.admit(step)
            if not outcome.ok:
                return outcome
            runner.plan(step)
            out = submodule.forward_batched(walk, ModelInputsFromEngine(
                request_ids=[rid], per_request_info={rid: info}, step=step,
            ))
            runner.commit(step)
            host = HostRows((rid,), out.check_stop_buffers)
            return out, submodule.check_stop_batched([rid], {rid: info}, host)

        def wait_ready():
            deadline = time.monotonic() + 10
            while not runner.admit_retrieve(rid, NODE, "decode").ready:
                assert time.monotonic() < deadline
                time.sleep(0.005)

        prompt = {"text_inputs": [torch.tensor([11, 12, 13])]}
        assert runner.admit_retrieve(rid, NODE, "prefill_text").ready
        refused = run("prefill_text", prompt)
        assert isinstance(refused.reason, StreamStarted), "the first admit starts the stream and turns the step away"
        wait_ready()
        out, stops = run("prefill_text", prompt)
        assert out.row_outputs["new_token"].tolist() == [7], "the prompt step emits the first token"
        assert out.check_stop_buffers[LAST_TOKEN].tolist() == [0] and stops == {}
        wait_ready()
        out, stops = run("decode", {"text_inputs": [torch.tensor([7])]})
        assert out.row_outputs["text_inputs"].tolist() == [8]
        assert stops == {rid: {"decode_loop"}}, "the last token ends the reply loop"
        [(_, body, _)] = server.requests
        assert body["prompt"] == [11, 12, 13] and body["max_tokens"] == 16 and body["seed"] == 1234
        assert submodule._stops(_info(rid, "prefill_text")) == {END_PARTITION}
    finally:
        resource.cleanup()
        server.close()
