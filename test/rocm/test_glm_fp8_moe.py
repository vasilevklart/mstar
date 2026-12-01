"""GLM's block-fp8 MoE on an AMD GPU: the grouped Triton kernels at every batch size,
routed by torch, against the block's own reference loop (each hit expert dequantized).

One TP8 rank of GLM-5.3-Flash (hidden 4096, 256 intermediate a rank, the SwiGLU clamp at
10) with fewer experts, eager and captured.

    pytest test/rocm/test_glm_fp8_moe.py
"""
import pytest
import torch

from mstar.model.glm5_next.components.moe import Glm5NextSparseMoeBlock
from mstar.model.glm5_next.config import Glm5NextModelConfig
from mstar.platforms import current_platform
from mstar.utils.fp8_block import Fp8BlockQuantConfig

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or not current_platform.has_fp8_dot(),
    reason="the fp8 MoE kernels on an AMD gfx942 / gfx950",
)


def block(*, hidden=4096, inter=256, experts=64, top_k=8, limit=10.0, seed=0):
    cfg = Glm5NextModelConfig.reduced()
    cfg.hidden_size, cfg.moe_intermediate_size = hidden, inter
    cfg.n_routed_experts, cfg.num_experts_per_tok = experts, top_k
    cfg.swiglu_limit = limit
    cfg.quantization_config = Fp8BlockQuantConfig(weight_block_size=(128, 128))
    cfg.moe_quant_kernel = "auto"
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.bfloat16)
    try:
        b = Glm5NextSparseMoeBlock(cfg).cuda()
    finally:
        torch.set_default_dtype(torch.float32)
    with torch.no_grad():
        for name, p in b.named_parameters():
            if p.dtype == torch.uint8:
                w = torch.randn(p.shape, device="cuda") * 0.06
                p.copy_(w.to(torch.float8_e4m3fn).view(torch.uint8))
            elif "scale_inv" in name:
                p.uniform_(0.5, 2.0)
            elif name.endswith("e_score_correction_bias"):
                p.normal_(0.0, 0.5)
            else:
                p.normal_(0.0, 0.02)
    b.process_weights_after_loading("cuda")
    return b


def reference(b, x):
    w, ids, _ = b.gate(x)
    return b._dispatch_clamped(x, w, ids) + b.shared_expert(x)


def test_the_block_takes_the_grouped_kernels_and_torch_routing():
    b = block()
    assert b._use_fused and not b._decode_kernels
    assert b.gate._route_op is None and b.gate._topk_op is None


@pytest.mark.parametrize("tokens", [1, 3, 8, 64, 65, 300, 2048])
def test_matches_the_reference_loop(tokens):
    b = block()
    x = torch.randn(tokens, b.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = b(x)
        ref = reference(b, x)
    # fp8 activations (one scale per 128 columns) against bf16 ones in the loop
    torch.testing.assert_close(out.float(), ref.float(), atol=3e-2, rtol=6e-2)


def test_a_captured_decode_replays_new_tokens():
    b = block()
    x = torch.randn(8, b.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        b(x)  # build the align op and compile the kernels outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = b(x)
        for seed in (1, 2):
            torch.manual_seed(seed)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.testing.assert_close(out.float(), reference(b, x).float(), atol=3e-2, rtol=6e-2)
