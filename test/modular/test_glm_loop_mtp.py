"""GLM-5.4's MTP draft module on its layer of the model's own pools, against the math written out over transformers'
decoder layer. Transformers has no MTP forward: the fusion around the layer is vLLM's."""
from __future__ import annotations

import sys
import types

import pytest
import torch

pytest.importorskip("transformers.models.glm_loop", reason="the reference is transformers' glm_loop (#52355)")

from transformers.models.glm_loop.modeling_glm_loop import GlmLoopDecoderLayer, GlmLoopRotaryEmbedding  # noqa: E402

from mstar.engine.resources.kv import manager as kv_mod  # noqa: E402
from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM  # noqa: E402
from mstar.model.glm_loop.config import GlmLoopModelConfig  # noqa: E402
from mstar.model.glm_loop.tests.testing import DrawingSampler, LoopEngine, compare, reference_config  # noqa: E402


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
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _language_model(config: GlmLoopModelConfig) -> GlmLoopForCausalLM:
    torch.manual_seed(3)
    lm = GlmLoopForCausalLM(config)
    with torch.no_grad():
        for param in lm.parameters():
            if param.dim() > 1:
                torch.nn.init.normal_(param, std=param.shape[-1] ** -0.5)
    return lm


def _reference_layer(config: GlmLoopModelConfig, mtp) -> GlmLoopDecoderLayer:
    """Transformers' decoder layer at the MTP layer's index, with ``mtp``'s weights."""
    longer = GlmLoopModelConfig.reduced(num_hidden_layers=10, loop_coda_layers=3, index_topk=config.index_topk)
    text = reference_config(longer).text_config
    text._attn_implementation = "eager"
    layer = GlmLoopDecoderLayer(text, config.num_hidden_layers).float().eval()
    ours, state = dict(mtp.transformer_layer.named_parameters()), {}
    for name in layer.state_dict():
        mine = name.replace("shared_experts", "shared_expert")
        if name.endswith(("shared_experts.gate_proj.weight", "shared_experts.up_proj.weight")):
            gate, up = ours["mlp.shared_expert.gate_up_proj.weight"].chunk(2)
            state[name] = gate if "gate_proj" in name else up
        else:
            state[name] = ours[mine]
    layer.load_state_dict({name: tensor.detach().clone() for name, tensor in state.items()})
    return layer, GlmLoopRotaryEmbedding(text)


def _causal(n: int) -> torch.Tensor:
    return torch.full((n, n), torch.finfo(torch.float32).min).triu(1)[None, None]


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


@pytest.mark.parametrize("topk", [64, 128])
@torch.no_grad()
def test_the_mtp_passes_match_the_reference_layer(topk):
    """A 100-token prompt's pass, whose rows attend their own 64 picks or every entry, and the draft pass after it, one
    row at its place in the verify step's block, which picks and attends as the pass over all its rows would."""
    config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=2, index_topk=topk)
    lm = _language_model(config)
    mtp, eps = lm.mtp, config.rms_norm_eps
    layer, rotary = _reference_layer(config, mtp)
    engine = LoopEngine(config, None, lm=lm, sampler=DrawingSampler())
    n = 100
    ids = torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(2))
    given, out = [], []
    forward, block_row = mtp.forward, mtp.forward_block_row

    def whole(embeds, hidden, position_ids, ropes, keep=None):
        """Every row's output, of which the caller takes ``keep``."""
        given.append((embeds.clone(), hidden.clone(), position_ids.clone()))
        out.append(forward(embeds, hidden, position_ids, ropes))
        return out[-1].index_select(0, keep)

    def draft(embeds, hidden, position_ids, *args):
        given.append((embeds.clone(), hidden.clone(), position_ids.clone()))
        out.append(block_row(embeds, hidden, position_ids, *args))
        return out[-1]

    mtp.forward, mtp.forward_block_row = whole, draft
    # the prompt's pass, then one verify step: a draft pass, and the block's pass, which starts over the draft's entry
    engine.generate({1: ids}, 2)
    assert mtp._chain.picks is None
    # the same seed from the pass as served, whose FFN runs on the kept rows alone
    served = LoopEngine(config, None, lm=_language_model(config), sampler=DrawingSampler())
    served.generate({1: ids}, 1)
    torch.testing.assert_close(served.seed(1)[0], out[0][-1], rtol=0, atol=1e-5)
    given, out = given[:2], out[:2]
    assert torch.equal(given[1][1], out[0][-1:]), "the draft pass chains the prompt's last output"

    embeds, hidden, at = (torch.cat(each) for each in zip(*given, strict=True))
    assert at.tolist() == list(range(1, len(at) + 1))
    fused = torch.cat([_rms_norm(embeds, mtp.enorm.weight, eps), _rms_norm(hidden, mtp.hnorm.weight, eps)], dim=-1)
    rows = (fused @ mtp.eh_proj.weight.T)[None]
    ropes = rotary(rows, at.long()[None, None].expand(3, 1, -1))
    want, _, _ = layer(rows, attention_mask=_causal(len(at)), position_embeddings=ropes)
    result = compare(torch.cat(out), _rms_norm(want[0], mtp.shared_head.norm.weight, eps))
    print(f"PARITY | MTP passes, topk {topk} | {result}")
    assert result.within(1e-4, 1 - 1e-8), result


@torch.no_grad()
def test_a_token_at_position_0_goes_in_with_no_embedding():
    """vLLM's fusion masks it, on the temporal axis of 3D positions; the hidden state beside it goes in whole."""
    config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=1)
    mtp = _language_model(config).mtp
    embeds, prev = torch.randn(3, 128), torch.randn(3, 128)
    at = torch.tensor([0, 1, 2])
    zeroed = torch.cat([torch.zeros(1, 128), embeds[1:]])
    whole = mtp.fuse(embeds, prev, at + 1)
    assert torch.equal(mtp.fuse(embeds, prev, at), mtp.fuse(zeroed, prev, at + 1))
    assert not torch.allclose(mtp.fuse(embeds, prev, at)[0], whole[0])
    # H and W at 0 mask nothing
    grid = torch.stack([at, at * 0, at * 0])
    assert torch.equal(mtp.fuse(embeds, prev, grid), mtp.fuse(embeds, prev, at))
    assert torch.equal(mtp.fuse(embeds, prev, grid + torch.tensor([[1], [0], [0]])), whole)
