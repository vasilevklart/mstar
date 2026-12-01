"""Gemma 4's vision tower and projection against transformers' on a tiny random config: one image's
patches, in the processor's row-major order for the reference and reordered cell by cell
(`cell_order`) for ours, give the same soft tokens."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

from mstar.model.gemma4.components.vision import Gemma4VisionTower, cell_order  # noqa: E402
from mstar.model.gemma4.config import VISION_TOKENS, Gemma4VisionConfig  # noqa: E402
from mstar.model.gemma4.weight_loader import load_vision_tensors  # noqa: E402

VISION = dict(
    hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
    head_dim=16, patch_size=4, pooling_kernel_size=3, position_embedding_size=64, rms_norm_eps=1e-6,
    rope_parameters={"rope_type": "default", "rope_theta": 100.0}, standardize=True,
)
TEXT_HIDDEN = 24


class _Within:
    """Bidirectional attention over one segment's adds at scale 1, what the declared within-step read
    runs."""

    def __init__(self):
        self.kv = {}

    def add(self, layer, *, k, v):
        self.kv[layer] = (k, v)

    def read(self, layer, q):
        k, v = self.kv[layer]
        out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), scale=1.0)
        return out.transpose(0, 1)


def _hf():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig as HFVision
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

    torch.manual_seed(0)
    config = HFVision(**VISION, attn_implementation="eager")
    tower = Gemma4VisionModel(config).eval()
    embed = Gemma4MultimodalEmbedder(config, Gemma4TextConfig(hidden_size=TEXT_HIDDEN)).eval()
    with torch.no_grad():
        for name, tensor in [*tower.named_parameters(), *tower.named_buffers()]:
            if name.endswith("norm.weight"):
                tensor.copy_(1 + 0.2 * torch.randn_like(tensor))
            elif name.endswith(("std_bias", "position_embedding_table")):
                tensor.normal_()
            elif name.endswith("std_scale"):
                tensor.uniform_(0.5, 1.5)
    return tower, embed


def test_the_tower_and_projection_match_transformers():
    hf_tower, hf_embed = _hf()
    config = Gemma4VisionConfig.from_dict(VISION)
    ours = Gemma4VisionTower(config, TEXT_HIDDEN).eval()
    state = {f"model.vision_tower.{k}": v for k, v in hf_tower.state_dict().items()}
    state |= {f"model.embed_vision.{k}": v for k, v in hf_embed.state_dict().items()}
    load_vision_tensors(ours, state.items())
    within = _Within()
    for layer in ours.layers:
        layer.self_attn.state = within

    # a 6 x 9 patch image (2 x 3 soft tokens), patches row-major with (x, y) positions
    w, h, k = 9, 6, VISION["pooling_kernel_size"]
    torch.manual_seed(1)
    pixels = torch.rand(h * w, 3 * VISION["patch_size"] ** 2)
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    positions = torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)
    with torch.no_grad():
        want = hf_embed(hf_tower(pixels[None], positions[None]).last_hidden_state)
        order = cell_order(w, h, k)
        hidden, cos, sin = ours.embed(pixels[order], positions[order])
        got = ours.project(ours.encode(hidden, cos, sin))
    assert got.shape == (h * w // k ** 2, TEXT_HIDDEN)
    torch.testing.assert_close(got, want.reshape(got.shape), rtol=1e-4, atol=1e-4)


def test_the_rope_frequencies_stay_fp32_through_a_cast():
    tower = Gemma4VisionTower(Gemma4VisionConfig.from_dict(VISION), TEXT_HIDDEN).to(torch.bfloat16)
    assert tower.rope.inv_freq.dtype == torch.float32


def test_the_state_key_is_the_vision_array():
    tower = Gemma4VisionTower(Gemma4VisionConfig.from_dict(VISION), TEXT_HIDDEN)
    handle = object()
    for layer in tower.layers:
        layer.self_attn.bind_state({VISION_TOKENS: handle})
    assert all(layer.self_attn.state is handle for layer in tower.layers)
