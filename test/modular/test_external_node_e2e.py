"""A deployment whose LLM node an OpenAI-compatible endpoint serves, end to end on CPU: a real server (API server,
data worker, conductor and the node's worker, each its own process) against a fake endpoint on loopback in this
process, with requests on the OpenAI chat route.

The model is Qwen3.5 served text-only, from a snapshot of Qwen3.5-0.8B's tokenizer, chat template and config.json
without its vision tower, so the graph is the text walks alone and the LLM node is the only node. No weights exist
or load, and no GPU is used. M* tokenizes the prompt with its own template and sends the token ids; the endpoint's
token ids come back through M*'s detokenizer and usage.

Covers a streamed reply (text, usage, finish reason, the ids and settings the endpoint got), a reply cut at
``max_tokens`` (finish reason ``length``), a non-streamed reply, concurrent requests sharing steps, an error from
the endpoint mid-stream reaching the client as an in-band error, and a client abort reaching the endpoint as a
closed connection.

Needs Linux (the worker's wake-up is an ``os.eventfd``), FastAPI, aiohttp, the ``mstar_rust`` extension, and
Qwen3.5-0.8B's tokenizer in the Hugging Face cache: nothing is downloaded. Runs on the Python frontend, and also on
mstar-server where one is found (``MSTAR_SERVER_BIN``). ``MSTAR_E2E_LOG_DIR`` keeps each server's log, and
``MSTAR_E2E_ROUNDS`` sets how many rounds of 8 concurrent requests run (4).
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(not hasattr(os, "eventfd"), reason="the worker's wake-up is an os.eventfd (Linux)"),
]
pytest.importorskip("aiohttp")
pytest.importorskip("fastapi")
pytest.importorskip("mstar_rust")
from external_endpoint import DONE, USAGE_EVENT, FakeEndpoint, _event  # noqa: E402

REPO = "Qwen/Qwen3.5-0.8B"
METADATA = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
REPLY = "Hello from the endpoint, one token at a time."
SERVER_START_S = 600


@pytest.fixture(scope="module")
def checkpoint():
    """A text-only Qwen3.5 snapshot with no weights, from the HF cache."""
    hub = pytest.importorskip("huggingface_hub")
    try:
        src = Path(hub.snapshot_download(REPO, allow_patterns=list(METADATA), local_files_only=True))
    except Exception as error:  # noqa: BLE001 -- any miss means the cache can't serve it offline
        pytest.skip(f"{REPO}'s tokenizer isn't in the Hugging Face cache: {error}")
    dst = Path(tempfile.mkdtemp(prefix="mstar-ext-ckpt-"))
    for name in METADATA:
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
    config = json.loads((dst / "config.json").read_text())
    config.pop("vision_config", None)  # the text walks alone: no vision_encoder node to place
    (dst / "config.json").write_text(json.dumps(config))
    yield dst
    shutil.rmtree(dst, ignore_errors=True)


@pytest.fixture(scope="module")
def tokenizer(checkpoint):
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(str(checkpoint))


class Script:
    """What the fake endpoint answers, picked by a marker word in the prompt it is sent."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reply_ids = tokenizer.encode(REPLY, add_special_tokens=False)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def __call__(self, attempt, body):
        prompt = self.tokenizer.decode(body.get("prompt") or [])
        ids = self.reply_ids
        if "MARK-error" in prompt:
            return [_event("x", ids=ids[:3]), 0.2, {"error": {"message": "model overloaded"}}, DONE]
        if "MARK-slow" in prompt:
            steps = []
            for _ in range(400):
                steps += [_event(" x", ids=self.ids(" x")), 0.02]
            return [*steps, _event("", finish="stop"), DONE]
        if "MARK-length" in prompt:
            cut = ids[: body["max_tokens"]]
            return [_event("x", ids=cut[:2]), _event("x", ids=cut[2:]), _event("", finish="length"), DONE]
        if "MARK-echo" in prompt:
            # a reply that names the request, so concurrent replies can't be mixed up
            word = prompt.split("MARK-echo-")[1].split()[0]
            return [*(_event("x", ids=[i]) for i in self.ids(f"reply {word}")), _event("", finish="stop"), DONE]
        usage = {**USAGE_EVENT, "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(ids)}}
        return [*(_event("x", ids=ids[i:i + 2]) for i in range(0, len(ids), 2)), _event("", finish="stop"), usage, DONE]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """``mstar`` serving a config from its own process group, stopped the way test/e2e stops one."""

    def __init__(self, config: dict, frontend: str):
        self.dir = Path(tempfile.mkdtemp(prefix="mx-"))
        (self.dir / "s").mkdir()
        self.port = _free_port()
        path = self.dir / "config.yaml"
        path.write_text(json.dumps(config))  # JSON is YAML
        self.log_path = self.dir / "server.log"
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        argv = [
            sys.executable, "-m", "mstar.api_server.entrypoint", "--config", str(path), "--host", "127.0.0.1",
            "--port", str(self.port), "--socket-path-prefix", f"{self.dir}/s/", "--upload-dir", f"{self.dir}/up",
            "--tensor-comm-protocol", "SHM", "--log-level", "INFO",
        ]
        if frontend == "python":
            argv.append("--python-frontend")
        self.log = open(self.log_path, "wb")  # noqa: SIM115 -- closed in stop()
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def tail(self, lines=80) -> str:
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])

    def wait_ready(self):
        deadline = time.monotonic() + SERVER_START_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise AssertionError(f"server exited with {self.proc.returncode}:\n{self.tail()}")
            try:
                status, _ = self.get("/health")
                if status == 200:
                    return
            except OSError:
                pass
            time.sleep(1)
        raise AssertionError(f"server not ready in {SERVER_START_S}s:\n{self.tail()}")

    def get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def chat(self, content, **body):
        """A non-streamed chat completion: (status, parsed body)."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            payload = {"model": "qwen", "messages": [{"role": "user", "content": content}], **body}
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read() or b"null")
        finally:
            conn.close()

    def stream(self, content, stop_after=None, **body):
        """A streamed chat completion's SSE events, parsed, ``[DONE]`` as the string. With ``stop_after``, the
        connection closes once that many content deltas arrived. Returns (status, events)."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        payload = {"model": "qwen", "messages": [{"role": "user", "content": content}], "stream": True,
                   "stream_options": {"include_usage": True}, **body}
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        events, deltas = [], 0
        try:
            while True:
                line = response.readline()
                if not line:
                    break
                line = line.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                events.append(data if data == "[DONE]" else json.loads(data))
                if data == "[DONE]":
                    break
                if stop_after is not None and _content(events[-1:]):
                    deltas += 1
                    if deltas >= stop_after:
                        break
        finally:
            conn.close()
        return response.status, events

    def stop(self):
        if self.proc.poll() is None:
            try:
                # the API server's graceful stop, which stops its conductor, which stops the workers
                self.proc.send_signal(signal.SIGINT)
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(10)
            except ProcessLookupError:
                pass
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)  # anything of the group left behind
        except (ProcessLookupError, PermissionError):
            pass
        self.log.close()
        keep = os.environ.get("MSTAR_E2E_LOG_DIR")
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.log_path, Path(keep) / f"server-{self.port}.log")
        shutil.rmtree(self.dir, ignore_errors=True)


def _content(events) -> str:
    return "".join(
        choice.get("delta", {}).get("content") or ""
        for event in events if isinstance(event, dict) for choice in event.get("choices", ())
    )


def _frontends():
    yield "python"
    try:
        from mstar.api_server.rust_frontend import find_server_binary

        find_server_binary()
    except Exception:  # noqa: BLE001 -- no usable binary: the rust frontend's case skips
        yield pytest.param("rust", marks=pytest.mark.skip(reason="no mstar-server binary (MSTAR_SERVER_BIN)"))
    else:
        yield "rust"


@pytest.fixture(scope="module", params=list(_frontends()))
def served(request, checkpoint, tokenizer):
    """A server whose LLM node streams from a fake endpoint, and that endpoint."""
    script = Script(tokenizer)
    endpoint = FakeEndpoint(script)
    config = {
        "model": "qwen3_5_0.8b",
        "model_kwargs": {"model_path_hf": str(checkpoint)},
        "max_seq_len": 4096,
        "node_groups": [{
            "node_names": ["LLM"], "ranks": [0],
            "external": {"base_url": endpoint.base_url, "model": "fake-qwen", "max_in_flight": 8,
                         "read_timeout_s": 30.0},
        }],
    }
    server = Server(config, request.param)
    try:
        server.wait_ready()
        yield server, endpoint, script
    finally:
        server.stop()
        endpoint.close()


def _requests_with(endpoint, marker):
    return [body for _, body, _ in endpoint.requests if marker in endpoint.script.tokenizer.decode(body["prompt"])]


def test_a_streamed_reply_its_usage_and_what_the_endpoint_got(served):
    server, endpoint, script = served
    status, events = server.stream("Say hello. MARK-stream", max_tokens=32, temperature=0)
    assert status == 200, events
    assert events[-1] == "[DONE]" and not any("error" in e for e in events if isinstance(e, dict)), events
    assert _content(events) == REPLY, "the endpoint's ids, detokenized by M*"
    finishes = [c["finish_reason"] for e in events if isinstance(e, dict) for c in e.get("choices", ())]
    assert finishes[-1] == "stop"
    [usage] = [e["usage"] for e in events if isinstance(e, dict) and e.get("usage")]

    [body] = _requests_with(endpoint, "MARK-stream")
    prompt = script.tokenizer.decode(body["prompt"])
    assert "Say hello. MARK-stream" in prompt and "<|im_start|>assistant" in prompt, "M*'s chat template, as ids"
    assert body["max_tokens"] == 32 and body["temperature"] == 0.0 and body["stream"] is True
    assert usage == {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(script.reply_ids),
                     "total_tokens": len(body["prompt"]) + len(script.reply_ids)}, "M*'s own count"


def test_a_reply_cut_at_max_tokens_finishes_with_length(served):
    server, endpoint, script = served
    status, events = server.stream("Count. MARK-length", max_tokens=4)
    assert status == 200 and events[-1] == "[DONE]", events
    assert _content(events) == script.tokenizer.decode(script.reply_ids[:4])
    finishes = [c["finish_reason"] for e in events if isinstance(e, dict) for c in e.get("choices", ())]
    assert finishes[-1] == "length"
    [usage] = [e["usage"] for e in events if isinstance(e, dict) and e.get("usage")]
    assert usage["completion_tokens"] == 4
    [body] = _requests_with(endpoint, "MARK-length")
    assert body["max_tokens"] == 4


def test_a_non_streamed_reply(served):
    server, endpoint, script = served
    status, body = server.chat("Say hello. MARK-plain", max_tokens=32)
    assert status == 200, body
    [choice] = body["choices"]
    assert choice["message"]["content"] == REPLY and choice["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] == len(script.reply_ids)


def test_concurrent_requests_each_get_their_own_reply(served):
    """Rounds of concurrent requests, so prompt rows and reply rows share steps: the endpoint gets each request's
    prompt once, and each client gets its own request's reply."""
    server, endpoint, script = served

    def one(word, replies):
        status, events = server.stream(f"Echo. MARK-echo-{word} please", max_tokens=16)
        replies[word] = _content(events) if status == 200 else f"status {status}: {events}"

    for round_ in range(int(os.environ.get("MSTAR_E2E_ROUNDS", "4"))):
        words = [f"r{round_}w{i}" for i in range(8)]
        replies: dict[str, str] = {}
        threads = [threading.Thread(target=one, args=(w, replies)) for w in words]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        sent = sorted(
            prompt.split("MARK-echo-")[1].split()[0]
            for prompt in (script.tokenizer.decode(body["prompt"]) for _, body, _ in endpoint.requests)
            if f"MARK-echo-r{round_}w" in prompt
        )
        assert sent == sorted(words), f"round {round_}: the endpoint got prompts for {sent}"
        assert replies == {w: f"reply {w}" for w in words}, f"round {round_}"


def test_an_endpoint_error_mid_stream_reaches_the_client(served):
    server, endpoint, script = served
    status, events = server.stream("Fail. MARK-error", max_tokens=32)
    assert status == 200, "the stream had opened"
    errors = [e["error"] for e in events if isinstance(e, dict) and "error" in e]
    assert len(errors) == 1 and "model overloaded" in errors[0]["message"], events
    finishes = [c["finish_reason"] for e in events if isinstance(e, dict) for c in e.get("choices", ())]
    assert "stop" not in finishes and "length" not in finishes, "no clean finish after an error"
    assert len(_requests_with(endpoint, "MARK-error")) == 1, "nothing is retried once output went out"
    # the server is still serving
    assert server.chat("Say hello. MARK-after-error", max_tokens=32)[0] == 200


def test_a_client_abort_closes_the_endpoints_connection(served):
    server, endpoint, script = served
    status, events = server.stream("Go slow. MARK-slow", stop_after=3, max_tokens=1000)
    assert status == 200 and _content(events).startswith(" x"), events
    deadline = time.monotonic() + 30
    while not any("MARK-slow" in script.tokenizer.decode(body["prompt"]) for body in endpoint.dropped):
        assert time.monotonic() < deadline, "the client's abort never reached the endpoint as a closed connection"
        time.sleep(0.05)
    assert server.chat("Say hello. MARK-after-abort", max_tokens=32)[0] == 200
