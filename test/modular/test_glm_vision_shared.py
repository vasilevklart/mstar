"""The GLM-5 family's vision tower (``components/glm_vision.py``) on CPU, unclamped as GLM-5.4 runs it: against
transformers' GLM-5.4 tower where that version is installed, and against GLM-5.3-Flash's with a limit nothing reaches
otherwise. ``test_glm5next_vision.py`` holds the clamped tower and the node.

Tiny random weights; per-frame SDPA stands in for the ragged attention resource.
"""
from __future__ import annotations

import dataclasses
import importlib

import pytest
import torch

from mstar.model.components.diffusion.attention import FrameSDPA
from mstar.model.components.glm_vision import GlmVisionMLP, GlmVisionModel, GlmVisionProjector, swiglu
from mstar.model.components.qwen3_vit import vision_position_ids, vision_seq_lengths
from mstar.model.glm5_next.components.vision import Glm5NextVisionModel
from mstar.model.glm5_next.config import Glm5NextVisionConfig
from mstar.model.keys import VISION_ATTN, VISION_TOKENS

# two images, and a video's two frame groups, each its own attention segment
GRID = [(1, 4, 6), (1, 2, 4), (1, 4, 4), (1, 4, 4)]
LIMIT = 10.0
# the largest difference two towers that compute the same thing may show, relative to the largest output
TOLERANCE = 1e-5
DTYPES = [torch.float32, torch.bfloat16]


def _config(limit: float | None, **changes) -> Glm5NextVisionConfig:
    """A reduced tower's config whose output is as wide as another LLM than GLM-5.3's reduced one."""
    return dataclasses.replace(Glm5NextVisionConfig.reduced(96), swiglu_limit=limit, **changes)


def _hf(package: str):
    """transformers' module of ``package`` and its vision tower and config classes."""
    pytest.importorskip(f"transformers.models.{package}")
    module = importlib.import_module(f"transformers.models.{package}.modeling_{package}")
    prefix = {"glm_loop": "GlmLoop", "glm5_next": "Glm5Next"}[package]
    return module, getattr(module, f"{prefix}VisionModel"), getattr(module, f"{prefix}VisionConfig")


def _hf_config(cls, config: Glm5NextVisionConfig, limit: float | None):
    return cls(
        depth=config.depth, hidden_size=config.hidden_size, num_heads=config.num_heads,
        intermediate_size=config.intermediate_size, out_hidden_size=config.out_hidden_size,
        projection_intermediate_size=config.projection_intermediate_size, swiglu_limit=limit,
    )


def _reference(package: str, limit: float | None, dtype: torch.dtype = torch.float32):
    """transformers' tower with random weights, large enough that its gates pass `LIMIT`."""
    _, tower, config = _hf(package)
    torch.manual_seed(0)
    reference = tower(_hf_config(config, _config(None), limit)).eval()
    with torch.no_grad():
        for name, param in reference.named_parameters():
            param.normal_(0, 1.5 if "gate_proj" in name or "up_proj" in name else 0.2)
    return reference.to(dtype)


def _ours(reference, limit: float | None, dtype: torch.dtype = torch.float32) -> GlmVisionModel:
    ours = GlmVisionModel(_config(limit)).to(dtype).eval()
    assert ours.load_weights(reference.state_dict().items(), "") == {name for name, _ in ours.named_parameters()}
    for block in ours.blocks:
        block.attn.bind_resources({VISION_ATTN: FrameSDPA(vision_seq_lengths(GRID))})
    return ours


def _run(reference, ours, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    pixels = torch.randn(sum(t * h * w for t, h, w in GRID), 3 * 2 * 14 * 14).to(dtype)
    with torch.no_grad():
        want = reference(pixels, grid_thw=torch.tensor(GRID)).pooler_output.float()
        got = ours(pixels, vision_position_ids(GRID, 2)).float()
    assert got.shape == want.shape == (16, 96)
    return got, want


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).abs().max() / want.abs().max())


# --- the tower ---------------------------------------------------------------


# GLM-5.3-Flash's reference clamps at whatever limit it gets, so one nothing reaches leaves GLM-5.4's tower
@pytest.mark.parametrize("package, limit", [("glm_loop", None), ("glm5_next", 1e9)])
def test_the_unclamped_tower_matches_transformers(package, limit):
    reference = _reference(package, limit)
    got, want = _run(reference, _ours(reference, None))
    print(f"{package}: max relative diff {_relative(got, want):.3g}")
    assert _relative(got, want) < TOLERANCE


@pytest.mark.parametrize("package, limit", [("glm_loop", None), ("glm5_next", 1e9)])
def test_a_clamp_shows_where_the_gates_reach_it(package, limit):
    """Negative control: the same weights and patches through the clamped tower leave the unclamped reference, and
    match the reference clamped at the same limit."""
    reference = _reference(package, limit)
    clamped = _ours(reference, LIMIT)
    got, want = _run(reference, clamped)
    print(f"{package}: clamped against unclamped, max relative diff {_relative(got, want):.3g}")
    assert _relative(got, want) > 100 * TOLERANCE
    got, want = _run(_reference(package, LIMIT), clamped)
    assert _relative(got, want) < TOLERANCE


def test_the_bf16_tower_stays_close_to_transformers():
    """bf16: the rope tables are rounded for the captured block loop's buffers and the norms round once, so the two
    agree to bf16's resolution, as GLM-5.3's do."""
    reference = _reference("glm_loop", None, torch.bfloat16)
    got, want = _run(reference, _ours(reference, None, torch.bfloat16), torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(got, want, dim=-1)
    print(f"bf16: min cosine {cos.min():.6f}")
    assert cos.min() > 0.999, cos.min()


# --- its parts, bit for bit --------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("limit", [None, LIMIT])
def test_the_swiglus_match_transformers_bits(dtype, limit):
    hf, _, config_cls = _hf("glm_loop")
    config, hf_config = _config(limit), _hf_config(config_cls, _config(limit), limit)
    torch.manual_seed(2)
    pairs = [
        (GlmVisionMLP(config), hf.GlmLoopVisionMLP(hf_config), config.hidden_size),
        (GlmVisionProjector(config), hf.GlmLoopVisionPatchMerger(
            config.out_hidden_size, config.projection_intermediate_size, "silu", limit, config.rms_norm_eps,
        ), config.out_hidden_size),
    ]
    for ours, reference, width in pairs:
        with torch.no_grad():
            for param in reference.parameters():
                param.normal_(0, 1)
        ours.load_state_dict(reference.state_dict())
        x = torch.randn(40, width, dtype=dtype)
        with torch.no_grad():
            assert torch.equal(ours.to(dtype)(x), reference.to(dtype)(x)), type(ours).__name__


def test_swiglu_clamps_only_with_a_limit():
    gate, up = torch.tensor([-20.0, 1.0, 20.0, 20.0]), torch.tensor([1.0, 2.0, -30.0, 30.0])
    silu = torch.nn.functional.silu
    for limit in (None, 0.0):
        assert torch.equal(swiglu(gate, up, limit), silu(gate) * up)
    want = silu(torch.tensor([-20.0, 1.0, 10.0, 10.0])) * torch.tensor([1.0, 2.0, -10.0, 10.0])
    assert torch.equal(swiglu(gate, up, LIMIT), want)


# --- names -------------------------------------------------------------------


def test_the_towers_parameters_are_the_checkpoints():
    """GLM-5.4's ``model.visual.*``: 347 tensors, with its LLM's width where GLM-5.3's has its own."""
    full = dataclasses.replace(Glm5NextVisionConfig(), out_hidden_size=6144, swiglu_limit=None)
    with torch.device("meta"):
        shapes = {name: tuple(param.shape) for name, param in GlmVisionModel(full).named_parameters()}
        assert shapes.keys() == dict(Glm5NextVisionModel(Glm5NextVisionConfig()).named_parameters()).keys()
    block = {
        "attn.qkv.weight": (3072, 1024), "attn.qkv.bias": (3072,), "attn.proj.weight": (1024, 1024),
        "attn.proj.bias": (1024,), "attn.q_norm.weight": (64,), "attn.k_norm.weight": (64,),
        "mlp.gate_proj.weight": (4096, 1024), "mlp.gate_proj.bias": (4096,), "mlp.up_proj.weight": (4096, 1024),
        "mlp.up_proj.bias": (4096,), "mlp.down_proj.weight": (1024, 4096), "mlp.down_proj.bias": (1024,),
        "norm1.weight": (1024,), "norm2.weight": (1024,),
    }
    want = {f"blocks.{i}.{name}": shape for i in range(24) for name, shape in block.items()} | {
        "patch_embed.proj.weight": (1024, 3, 2, 14, 14), "patch_embed.proj.bias": (1024,),
        "post_layernorm.weight": (1024,), "downsample.weight": (6144, 1024, 2, 2), "downsample.bias": (6144,),
        "merger.proj.weight": (6144, 6144), "merger.post_projection_norm.weight": (6144,),
        "merger.post_projection_norm.bias": (6144,), "merger.gate_proj.weight": (10240, 6144),
        "merger.up_proj.weight": (10240, 6144), "merger.down_proj.weight": (6144, 10240),
    }
    assert shapes == want and len(want) == 347


def test_the_tower_reads_the_array_and_names_the_model_it_is_given():
    tower = GlmVisionModel(_config(None), "patches", "GLM-5.4")
    assert [(block.attn.array, block.attn.layer) for block in tower.blocks] == [("patches", 0), ("patches", 1)]
    with pytest.raises(KeyError, match="GLM-5.4's vision tower has no parameter for checkpoint tensor 'v.extra'"):
        tower.load_weights([("v.extra", torch.zeros(1))], "v.")
    flash = Glm5NextVisionModel(_config(LIMIT))
    assert {block.attn.array for block in flash.blocks} == {VISION_TOKENS} and flash.model_name == "GLM-5.3-Flash"
