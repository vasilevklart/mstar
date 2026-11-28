"""The external node's resource (``mstar.integrations.external.resource``), driven through the real ``StepRunner``
lifecycle against a fake OpenAI-compatible endpoint on loopback, with no network.

A request is admitted against the in-flight budget. Its prompt step's first admit starts the stream and turns the
step away; the re-queued prompt step, and each later step, is ready once a token has landed for it and emits one
token, so the prompt step emits the reply's first token as a local prefill does. Covers streaming (one token per
step, the last one flagged, the endpoint's usage kept), a step mixing a prompt row with a reply row, the wake-up
when output lands, a mid-stream error as a terminal outcome with the endpoint's message, removal cancelling the
stream (also while the endpoint is silent), and the budget."""
from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("aiohttp")
from external_endpoint import DONE, USAGE_EVENT, FakeEndpoint, _event, _slow  # noqa: E402

from mstar.engine.resources import StepContext, StepRunner, SubmoduleStep  # noqa: E402
from mstar.integrations.external.config import ExternalEndpoint  # noqa: E402
from mstar.integrations.external.openai_stream import SamplingSettings  # noqa: E402
from mstar.integrations.external.resource import (  # noqa: E402
    ExternalStep,
    ExternalStream,
    ExternalStreamSpec,
    StreamStarted,
)

pytestmark = pytest.mark.timeout(60)

NODE = "LLM"
KEY = "external"
SETTINGS = SamplingSettings(max_tokens=8, temperature=0.0)
PROMPT = [101, 102, 103]
PREFILL = "prefill_text"


class Node:
    """The external resource behind a real ``StepRunner``, stepped the way an engine steps a node: readiness
    through ``admit_retrieve``, then admit, plan and commit, and a step whose admit refuses it re-queued."""

    def __init__(self, server: FakeEndpoint, **endpoint):
        self.woken = threading.Event()
        spec = ExternalStreamSpec(KEY, {NODE}, ExternalEndpoint(base_url=server.base_url, model="m", **endpoint))
        self.resource = ExternalStream.build(spec, None)
        self.resource.bind_wake(self.woken.set)
        self.runner = StepRunner({KEY: self.resource}, node_resources={NODE: [KEY]})

    def ready(self, rid, walk="decode"):
        return self.runner.admit_retrieve(rid, NODE, walk)

    @staticmethod
    def declare(rids, walk="decode", prompts=None):
        prompts = prompts or {}
        step = SubmoduleStep(steps={KEY: ExternalStep(prompts=prompts, settings=dict.fromkeys(prompts, SETTINGS))})
        step.set_ctx(StepContext(request_ids=list(rids), graph_walk=walk, slot=0, capture=False))
        return step

    def step(self, rids, walk="decode", prompts=None):
        step = self.declare(rids, walk, prompts)
        assert self.runner.admit(step).ok
        plan = self.runner.plan(step)[KEY]
        self.runner.commit(step)
        return plan

    def start(self, rid):
        """Admit ``rid`` and send its prompt step's first admit, which starts the stream and turns the step away."""
        assert self.ready(rid, PREFILL).ready
        outcome = self.runner.admit(self.declare([rid], PREFILL, {rid: PROMPT}))
        assert not outcome.ok and isinstance(outcome.reason, StreamStarted), outcome
        assert not outcome.reason.terminal, "the worker re-queues the step rather than failing the request"
        assert outcome.reason.request_ids == {rid}

    def prompt_step(self, rid):
        """The re-queued prompt step, which emits the first token."""
        return self.step([rid], PREFILL, {rid: PROMPT})

    def wait_ready(self, rid, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            outcome = self.ready(rid)
            if not outcome.ok or outcome.ready:
                return outcome
            time.sleep(0.005)
        raise AssertionError(f"request {rid} wasn't ready in {timeout}s")

    def drain(self, rid, first=True):
        """Step ``rid`` (its prompt step first, unless that ran) until a step flags its last token; returns the
        tokens."""
        tokens = []
        while True:
            outcome = self.wait_ready(rid)
            assert outcome.ok, outcome.reason
            plan = self.prompt_step(rid) if first else self.step([rid])
            first = False
            tokens += plan.token_ids.tolist()
            if plan.last[0]:
                return tokens


@pytest.fixture
def node():
    made = []

    def make(script, **endpoint):
        server = FakeEndpoint(script)
        made.append((server, Node(server, **endpoint)))
        return made[-1]

    yield make
    for server, n in made:
        n.resource.cleanup()
        server.close()


# --- streaming ---------------------------------------------------------------------------------------------------


def test_one_token_per_step_the_first_from_the_prompt_step_the_last_flagged(node):
    script = lambda attempt, body: [  # noqa: E731
        _event("Hel", ids=[11, 12]), _event("lo", ids=[13]), _event("", finish="stop"), USAGE_EVENT, DONE,
    ]
    server, n = node(script)
    rid = 7  # the worker's handle for the request
    n.start(rid)

    assert n.drain(rid) == [11, 12, 13], "every landed token is emitted, in order, one per step"
    assert n.woken.is_set(), "output landing wakes the worker"
    assert n.resource.emitted(rid) == 3
    usage = n.resource.usage(rid)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens) == (5, 3, 2)

    [(path, body, _)] = server.requests
    assert path == "/v1/completions" and body["prompt"] == PROMPT, "the prompt step's ids are what is sent"
    assert (body["max_tokens"], body["temperature"]) == (8, 0.0)


def test_a_one_token_reply_ends_on_the_prompt_step(node):
    server, n = node(lambda attempt, body: [_event("a", ids=[5]), _event("", finish="length"), DONE])
    n.start(1)
    assert n.wait_ready(1).ok
    plan = n.prompt_step(1)
    assert plan.token_ids.tolist() == [5] and plan.last == (True,), "the prompt step's token is flagged last"


def test_a_token_waits_for_the_one_after_it(node):
    """The step that emits the last token has to know it is the last, and the finish reason comes in an event of
    its own, so a token is held until the next one lands or the stream ends."""
    script = lambda attempt, body: [  # noqa: E731
        _event("a", ids=[1]), 0.3, _event("b", ids=[2]), _event("", finish="stop"), DONE,
    ]
    server, n = node(script)
    n.start(1)
    deadline = time.monotonic() + 10
    while not n.resource._rows[1].pending and time.monotonic() < deadline:
        assert not n.ready(1).ready
        time.sleep(0.005)
    assert n.resource._rows[1].pending, "the first token landed"
    assert not n.ready(1).ready, "one landed token, stream still open: not ready"
    assert n.drain(1) == [1, 2]


def test_a_step_mixing_a_new_prompt_with_a_running_reply(node):
    """A combined walk batches a new request's prompt row beside a running reply's row. The new row's stream starts
    at the step's admit, which turns the whole step away; once both rows have a token, the step runs."""
    server, n = node(lambda attempt, body: [_event("x", ids=[body["prompt"][0], 9]), _event("", finish="stop"), DONE])
    n.start(1)
    assert n.wait_ready(1).ok
    assert n.prompt_step(1).token_ids.tolist() == [101]

    assert n.ready(2, PREFILL).ready
    mixed = n.declare([1, 2], "mixed", {2: [201]})
    outcome = n.runner.admit(mixed)
    assert not outcome.ok and outcome.reason.request_ids == {2}, "only the new row's stream starts"
    assert list(n.resource._rows[1].pending) == [9], "the running row keeps its token for the re-queued step"
    assert n.wait_ready(1).ok and n.wait_ready(2).ok
    plan = n.step([1, 2], "mixed", {2: [201]})
    assert plan.token_ids.tolist() == [9, 201] and plan.last == (True, False)
    assert len(server.requests) == 2, "re-declaring the prompt row starts no second stream"


# --- failures ----------------------------------------------------------------------------------------------------


def test_error_mid_stream_fails_the_request_with_the_endpoints_message(node):
    script = lambda attempt, body: [  # noqa: E731
        _event("a", ids=[1]), _event("b", ids=[2]), 0.2, {"error": {"message": "model overloaded"}}, DONE,
    ]
    server, n = node(script, retries=3)
    n.start(1)
    assert n.wait_ready(1).ok
    assert n.prompt_step(1).token_ids.tolist() == [1]

    outcome = n.wait_ready(1)
    assert not outcome.ok and outcome.failed_resource == KEY
    assert outcome.reason.terminal, "the worker fails the request rather than rescanning it"
    assert "model overloaded" in outcome.reason.message and server.base_url in outcome.reason.message
    assert len(server.requests) == 1, "nothing is retried once output went out"


def test_text_without_token_ids_fails_the_request(node):
    server, n = node(lambda attempt, body: [_event("hi"), _event("", finish="stop"), DONE])
    n.start(1)
    outcome = n.wait_ready(1)
    assert not outcome.ok and outcome.reason.terminal
    assert "without token ids" in outcome.reason.message


# --- cancellation and budget -------------------------------------------------------------------------------------


def test_removing_the_request_closes_the_endpoints_connection(node):
    server, n = node(_slow)
    n.start(1)
    assert n.wait_ready(1).ok
    n.prompt_step(1)
    n.runner.remove_request(1)
    assert server.disconnected.wait(5), "the endpoint saw the connection close"
    assert n.resource.streams.in_flight() == 0


def test_removal_while_the_endpoint_is_silent(node):
    server, n = node(lambda attempt, body: [30.0, _event("late", ids=[1], finish="stop"), DONE])
    n.start(1)
    deadline = time.monotonic() + 10
    while not server.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.requests and not n.ready(1).ready
    n.runner.remove_request(1)
    assert server.disconnected.wait(5), "the endpoint saw the connection close before its first token"


def test_past_max_in_flight_a_request_waits_until_one_is_removed(node):
    server, n = node(_slow, max_in_flight=1)
    n.start(1)
    waiting = n.ready(2, PREFILL)
    assert waiting.queued, "past the budget a request waits for room, as for KV pages, rather than failing"
    assert n.runner.admit_waiting(lambda rid, node_name: None) == []

    n.runner.remove_request(1)
    assert n.runner.admit_waiting(lambda rid, node_name: None) == [(NODE, 2)]
    n.start(2)
    assert n.wait_ready(2).ok
