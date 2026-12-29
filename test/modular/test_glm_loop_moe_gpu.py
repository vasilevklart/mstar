"""GLM-5.4's MXFP8 and NVFP4 MoE block on a Blackwell GPU at a rank's own shapes, loaded as a checkpoint loads: its
routed experts against the exact computation the formats ask for, activations quantized and all, and captured."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from inkling2_experts_reference import fused_experts_quantized_reference, route_reference

from mstar.model.glm_loop.components.moe import BlockScaledSparseMoeBlock, build_mlp_for_layer
from mstar.model.glm_loop.config import GlmLoopModelConfig
from mstar.model.glm_loop.tests.testing import quantized_checkpoint
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or current_platform.cuda_capability(torch.device("cuda:0")) not in ((10, 0), (10, 3)),
    reason="the GEMMs are Blackwell's")

EXPERTS, LAYER = 16, 4


@pytest.fixture(scope="module", params=[("mxfp8", 8), ("nvfp4", 8), ("mxfp8", 4), ("nvfp4", 4)],
                ids=lambda p: f"{p[0]}-tp{p[1]}")
def loaded(request):
    """The block of one TP rank at GLM-5.4's widths, on 16 experts, and its checkpoint-layout operands."""
    weight_format, tp = request.param
    config = GlmLoopModelConfig.reduced_quantized(
        weight_format, dtype=torch.bfloat16, hidden_size=6144, moe_intermediate_size=2048, n_routed_experts=EXPERTS,
        num_experts_per_tok=8)
    prefix = f"model.language_model.layers.{LAYER}.mlp."
    gen = torch.Generator("cuda").manual_seed(tp)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, device="cuda") * shape[-1] ** -0.5

    tensors = {f"{prefix}experts.{e}.{proj}_proj.weight": draw(*shape) for e in range(EXPERTS)
               for proj, shape in (("gate", (2048, 6144)), ("up", (2048, 6144)), ("down", (6144, 2048)))}
    held, _ = quantized_checkpoint(tensors, config)
    group = SimpleNamespace(rank=tp - 3, world_size=tp, all_reduce=lambda x: x)
    with torch.device("meta"):
        block = build_mlp_for_layer(config, LAYER, comm_group=group)
    assert isinstance(block, BlockScaledSparseMoeBlock)
    block = block.to(torch.bfloat16).to_empty(device="cuda")
    for name, param in block.named_parameters():
        if name.endswith(("_scale_2", "e_score_correction_bias")):
            param.data = param.data.float()
    parts = {part.tensor: suffix for suffix, part in config.expert_parts(weight_format).items()}
    for name, tensor in held.items():
        _, expert, proj, part = name.removeprefix(prefix).split(".")
        if part in parts:
            param = getattr(block.experts, ("down_proj" if proj == "down_proj" else "gate_up_proj") + parts[part])
            param.weight_loader(param, tensor, f"{proj.removesuffix('_proj')}:{expert}")
    block.gate.weight.data.copy_(draw(EXPERTS, 6144) * 2)
    block.gate.e_score_correction_bias.data.copy_(draw(EXPERTS))
    for param in block.shared_expert.parameters():
        param.data.zero_()
    operands = [tensor.clone() for pair in block._operands() for tensor in pair]
    scales = [None, None]
    if weight_format == "nvfp4":
        scales = [getattr(block.experts, f"{proj}_scale_2")[:, 0].clone() for proj in ("gate_up_proj", "down_proj")]
    block.process_weights_after_loading()
    return weight_format, block, operands, scales


def _tokens(n: int, seed: int) -> torch.Tensor:
    return (torch.randn(n, 6144, generator=torch.Generator("cuda").manual_seed(seed), device="cuda") * 2).bfloat16()


def _exact(loaded, x: torch.Tensor) -> torch.Tensor:
    weight_format, block, (w13, s13, w2, s2), (a13, a2) = loaded
    one = torch.ones(1, device="cuda")
    ids, weights = route_reference(x, block.gate.weight, block.gate.e_score_correction_bias, 8, 2.5)
    return fused_experts_quantized_reference(
        x, weight_format, w13, s13, a13, one, w2, s2, a2, one, weights, ids, (0.0, 0.0))


@pytest.mark.parametrize("tokens", [1, 8, 257, 2048])
@torch.no_grad()
def test_a_ranks_experts_match_the_exact_computation(loaded, tokens):
    x = _tokens(tokens, tokens)
    got, want = loaded[1]._routed(x).float(), _exact(loaded, x).float()
    far = (got - want).norm(dim=1) / want.norm(dim=1)
    print(f"PARITY | {loaded[0]} I={loaded[1].inter}, {tokens} tokens | per token at most {float(far.max()):.2e}, "
          f"{float((got == want).float().mean()):.3f} of values the same bits")
    assert (far < 2e-2).float().mean() >= (1.0 if tokens <= 64 else 0.98)


@torch.no_grad()
def test_the_kernels_and_the_dequantized_loop_agree_to_the_activations_rounding(loaded):
    """The loop the CPU runs leaves the activations as they are: near the kernels' output, and not on it."""
    weight_format, block, (w13, s13, w2, s2), scales = loaded
    x = _tokens(64, 5)
    got = block._routed(x).float()
    exp, laid = block.experts, {}
    # the loop reads the checkpoint's layout
    for name, tensor in (("gate_up_proj_packed", w13), ("gate_up_proj_scale", s13), ("down_proj_packed", w2),
                         ("down_proj_scale", s2)):
        param = getattr(exp, name)
        laid[name], param.data = param.data, tensor.view(torch.uint8)
    try:
        loop = block._reference(x).float()
    finally:
        for name, data in laid.items():
            getattr(exp, name).data = data
    far = float((got - loop).norm() / loop.norm())
    print(f"PARITY | {weight_format} I={block.inter}, kernels against the loop | {far:.3f}")
    assert 1e-3 < far < {"mxfp8": 0.05, "nvfp4": 0.2}[weight_format]


@pytest.mark.parametrize("tokens", [2, 64, 1024])
@torch.no_grad()
def test_a_captured_block_replays_on_new_tokens(loaded, tokens):
    block = loaded[1]
    assert block.capturable
    static = _tokens(tokens, 1)
    block(static)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = block(static)
    for seed in (2, 3):
        x = _tokens(tokens, seed)
        static.copy_(x)
        graph.replay()
        assert torch.equal(out, block(x))
