"""Qwen3.5's rope frequencies stay fp32 under its nodes' bf16 precision policy.

In bf16 a frequency is off by up to 0.3 %, and the angle error grows with the distance
between two tokens (or patches), so long-range attention reads the wrong keys. Upstream
keeps both buffers in fp32, on every platform.
"""

import torch

from mstar.engine.precision import apply_loaded_precision
from mstar.model.components.mrope import compute_inv_freq
from mstar.model.qwen3_5.components.language_model import Qwen3_5ForCausalLM
from mstar.model.qwen3_5.components.vision import Qwen3_5VisionModel
from mstar.model.qwen3_5.config import FULL_ATTENTION, Qwen3_5Config, Qwen3_5VisionConfig
from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel

TEXT = Qwen3_5Config(
    num_hidden_layers=1, hidden_size=64, intermediate_size=128, layer_types=[FULL_ATTENTION],
    num_attention_heads=2, num_key_value_heads=1, head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_conv_kernel_dim=4, vocab_size=16, rms_norm_eps=1e-6, max_position_embeddings=64,
    rope_theta=10_000_000.0, mrope_section=[2, 1, 1], mrope_interleaved=True, partial_rotary_factor=0.25,
)
VISION = Qwen3_5VisionConfig(
    depth=1, hidden_size=64, intermediate_size=128, num_heads=2, in_channels=3, patch_size=2,
    temporal_patch_size=1, spatial_merge_size=1, num_position_embeddings=4, out_hidden_size=64,
)


def _node(node_name: str, make) -> torch.nn.Module:
    """``make()`` loaded as the model loads a node: built under the node's policy, then
    the policy applied to the submodule, which holds the model as ``model``."""
    model = Qwen3_5DenseModel.__new__(Qwen3_5DenseModel)
    model.config = TEXT
    precision = model.get_node_precision(node_name)
    submodule = torch.nn.Module()
    submodule.model = Qwen3_5DenseModel._build(make, precision, "cpu", "model")
    return apply_loaded_precision(submodule, precision).model


def _far_off(freq: torch.Tensor, position: float) -> torch.Tensor:
    """How far a bf16-rounded ``freq`` puts cos at ``position``, against float64."""
    truth = (freq.double() * position).cos()
    return ((freq.bfloat16().double() * position).cos() - truth).abs()


def test_the_text_rope_frequencies_stay_fp32_in_a_bf16_llm():
    lm = _node("LLM", lambda: Qwen3_5ForCausalLM(TEXT)).model
    assert lm.embed_tokens.weight.dtype is torch.bfloat16
    want = compute_inv_freq(TEXT.rotary_dim, TEXT.rope_theta)
    assert lm.inv_freq.dtype is torch.float32
    assert torch.equal(lm.inv_freq, want)
    # far along a long prompt a rounded frequency lands on another angle
    position = 20_000.0
    cos, _ = lm.build_cos_sin(torch.full((3, 1), position), torch.float32)
    truth = (want[1].double() * position).cos()
    assert _far_off(want[1], position) > 0.1
    assert abs(cos[0, 1].double() - truth) < 1e-3


def test_the_vision_rope_frequencies_stay_fp32_in_a_bf16_tower():
    tower = _node("vision_encoder", lambda: Qwen3_5VisionModel(VISION))
    assert tower.pos_embed.weight.dtype is torch.bfloat16
    rope = tower.rotary_pos_emb
    dim = 16  # half the head
    want = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    assert rope.inv_freq.dtype is torch.float32
    assert torch.equal(rope.inv_freq, want)
    cos, _ = rope(torch.tensor([[0, 255]]))
    truth = (want.double() * 255.0).cos()
    assert _far_off(want, 255.0).max() > 0.01
    torch.testing.assert_close(cos[0, dim // 2:dim].double(), truth, atol=1e-4, rtol=0)
