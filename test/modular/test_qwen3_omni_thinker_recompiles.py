"""A new request id never recompiles the Thinker's forwards: neither the batched forward, which
runs captured and compiled, nor the unbatched one, for a step no capture fits. Each forward is the
real ``ThinkerSubmodule``'s over stub layers and handles, compiled by Dynamo with the eager backend
(its guards, no compiler), on CPU."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch._dynamo.convert_frame import register_bytecode_hook

from mstar.conductor.request_info import FINAL_PREFILL
from mstar.model.qwen3_omni.config import THINKER_KV, THINKER_SAMPLER
from mstar.model.qwen3_omni.submodules import ThinkerSubmodule
from mstar.model.submodule_base import ModelInputsFromEngine

HIDDEN = 4
VOCAB = 16


class _Head(nn.Module):
    """Highest for the token the row's first column names."""

    def forward(self, hidden):
        return -(torch.arange(VOCAB, dtype=hidden.dtype) - hidden[..., :1]) ** 2


class _Layers(nn.Module):
    """Layer 0 is the input and layer N the input plus 100."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.lm_head = _Head()
        with torch.no_grad():
            self.model.embed_tokens.weight.copy_(torch.arange(VOCAB, dtype=torch.float)[:, None].expand(VOCAB, HIDDEN))

    def forward(self, input_embeds, keep_states=True, **kwargs):
        return input_embeds, input_embeds if keep_states else None, input_embeds + 100


class _Kv:
    """The Thinker's KV handle as the forwards read it: this step's positions and each row's last token."""

    def __init__(self, seq_lens):
        self.seq_lens = seq_lens
        self.label = "thinker"
        self.positions = SimpleNamespace(pos_ids=lambda label: torch.arange(sum(seq_lens)))

    def _check_open(self, name):
        pass

    def at_last_token(self, x, label=None):
        return x[torch.tensor(self.seq_lens).cumsum(0) - 1]


def _sampler():
    """The sampler handle as ``sample`` reads it: the row's best token."""
    return SimpleNamespace(
        _open=True, _drawn=0, rows=(), sampler=SimpleNamespace(draws=1 << 30),
        resource=SimpleNamespace(sample=lambda rows, logits: logits.argmax(-1)),
    )


def _thinker(seq_lens=(1, 1)):
    thinker = ThinkerSubmodule(_Layers(), SimpleNamespace(
        im_end_token_id=VOCAB - 1, thinker_head_dim=128, thinker_text=SimpleNamespace(rope_theta=1e6),
        vision=SimpleNamespace(deepstack_visual_indexes=[1, 2]), thinker_hidden_size=HIDDEN,
    ))
    thinker.bind_state({THINKER_KV: _Kv(list(seq_lens)), THINKER_SAMPLER: _sampler()})
    return thinker


def _engine_inputs(rids):
    info = SimpleNamespace(step_metadata={"audio_output": True, FINAL_PREFILL: True})
    return ModelInputsFromEngine(request_ids=list(rids), per_request_info=dict.fromkeys(rids, info))


def _walk_inputs(walk, n):
    """A decode step embeds its rows' tokens; a prefill step takes its rows' embeds."""
    tokens = torch.arange(1, n + 1)
    if walk == "prefill_text":
        return {"input_embeds": tokens[:, None].float().expand(n, HIDDEN)}
    return {"input_ids": tokens}


class _Compiles:
    """The frames Dynamo compiles while it is open."""

    def __enter__(self):
        self.frames = []
        self._handle = register_bytecode_hook(lambda code, _: self.frames.append(code.co_name))
        return self.frames

    def __exit__(self, *_):
        self._handle.remove()


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("walk", ["thinker_decode", "thinker_text_decode", "prefill_text"])
def test_new_request_ids_do_not_recompile_the_batched_forward(walk):
    thinker = _thinker()
    compiled = torch.compile(thinker.forward_batched, backend="eager")

    with _Compiles() as frames:
        first = compiled(walk, _engine_inputs([-2, -3]), **_walk_inputs(walk, 2))
    assert frames, "the forward was not compiled, so this test shows nothing"
    # the same ids again: a recompile here is the forward's own state settling (the decode rope's
    # frequencies are built on its first call), not the ids
    compiled(walk, _engine_inputs([-2, -3]), **_walk_inputs(walk, 2))
    with _Compiles() as frames:
        second = compiled(walk, _engine_inputs([0, 1]), **_walk_inputs(walk, 2))
    assert frames == []
    assert torch.equal(first.row_outputs["new_token"], second.row_outputs["new_token"])
    assert first.row_outputs["new_token"].tolist() == [1, 2]


@pytest.mark.parametrize("walk", ["thinker_decode", "prefill_text"])
def test_new_request_ids_do_not_recompile_the_unbatched_forward(walk):
    thinker = _thinker(seq_lens=(1,))
    compiled = torch.compile(thinker.forward, backend="eager")

    with _Compiles() as frames:
        first = compiled(walk, _engine_inputs([0]), **_walk_inputs(walk, 1))
    assert frames, "the forward was not compiled, so this test shows nothing"
    compiled(walk, _engine_inputs([0]), **_walk_inputs(walk, 1))
    with _Compiles() as frames:
        second = compiled(walk, _engine_inputs([1]), **_walk_inputs(walk, 1))
    assert frames == []
    assert first["new_token"][0].tolist() == second["new_token"][0].tolist() == [1]


def test_a_frame_that_reads_the_ids_does_recompile():
    """The guard these tests are about, so the ones above can fail."""
    sampler = _sampler()

    def forward(engine_inputs, logits):
        tokens = sampler.resource.sample(sampler.rows, logits)
        return {rid: tokens[i:i + 1] for i, rid in enumerate(engine_inputs.request_ids)}

    compiled = torch.compile(forward, backend="eager")
    logits = torch.zeros(2, VOCAB)

    compiled(_engine_inputs([-2, -3]), logits)
    with _Compiles() as frames:
        compiled(_engine_inputs([0, 1]), logits)
    assert frames
