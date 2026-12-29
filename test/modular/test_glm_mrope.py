"""GLM-5.4's MRoPE layout and Hadamard (``components/mrope.py``) on CPU: values written out by hand, and transformers'
GLM-5.4 functions where that version is installed: bit for bit, but the Hadamard's sums, which add in another order."""
from __future__ import annotations

import importlib
import math
import types
from functools import partial

import pytest
import torch

from mstar.model.components.mrope import (
    apply_interleaved_mrope,
    compute_inv_freq,
    deinterleave_pairs,
    glm_mrope_axes,
    glm_mrope_cos_sin,
    hadamard_matrix,
    layout_extent,
    layout_position_ids,
    normalized_hadamard,
    recompose_frequencies,
)

SECTION = [8, 12, 12]
AXES = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
THETA = 8_000_000
DTYPES = [torch.float32, torch.bfloat16]


@pytest.fixture
def hf():
    """transformers' GLM-5.4 module, which no release has yet."""
    pytest.importorskip("transformers.models.glm_loop")
    return importlib.import_module("transformers.models.glm_loop.modeling_glm_loop")


def _positions(tokens: int = 64) -> torch.Tensor:
    """Positions on three grids that don't agree, up to the model's 1M context."""
    return torch.randint(0, 1 << 20, (3, tokens), generator=torch.Generator().manual_seed(0))


# --- by hand -----------------------------------------------------------------


def test_axes_skip_a_used_up_section():
    assert glm_mrope_axes(SECTION).tolist() == AXES
    assert [AXES.count(axis) for axis in range(3)] == SECTION
    assert glm_mrope_axes([1, 3, 2]).tolist() == [0, 1, 2, 1, 1, 2]


def test_each_pair_turns_by_its_own_grids_position():
    position = (5, 7, 11)
    cos, sin = glm_mrope_cos_sin(torch.tensor(position)[:, None], compute_inv_freq(64, THETA), glm_mrope_axes(SECTION))
    assert cos.shape == sin.shape == (1, 32) and cos.dtype == sin.dtype == torch.float32
    angles = [position[axis] * THETA ** (-i / 32) for i, axis in enumerate(AXES)]
    torch.testing.assert_close(cos[0], torch.tensor([math.cos(a) for a in angles]), rtol=0, atol=1e-6)
    torch.testing.assert_close(sin[0], torch.tensor([math.sin(a) for a in angles]), rtol=0, atol=1e-6)


def test_text_turns_as_one_dimensional_rope():
    positions, inv_freq = torch.arange(300), compute_inv_freq(64, THETA)
    cos, sin = glm_mrope_cos_sin(positions.expand(3, -1), inv_freq, glm_mrope_axes(SECTION))
    angles = positions[:, None].float() * inv_freq
    assert torch.equal(cos, angles.cos()) and torch.equal(sin, angles.sin())


def test_pairs_turn_in_place():
    # a quarter turn of the first pair and none of the second, on two heads
    x = torch.tensor([[[1.0, 0.0, 3.0, 4.0], [0.0, 2.0, 5.0, 6.0]]])
    out = apply_interleaved_mrope(x, torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 0.0]]))
    assert out.tolist() == [[[0.0, 1.0, 3.0, 4.0], [-2.0, 0.0, 5.0, 6.0]]]
    assert deinterleave_pairs(torch.arange(6)).tolist() == [0, 2, 4, 1, 3, 5]


def test_fp32_tables_round_a_bf16_row_once():
    torch.manual_seed(0)
    x = torch.randn(64, 4, 64, dtype=torch.bfloat16)
    cos, sin = glm_mrope_cos_sin(_positions(), compute_inv_freq(64, THETA), glm_mrope_axes(SECTION))
    out = apply_interleaved_mrope(x, cos, sin)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, apply_interleaved_mrope(x.float(), cos, sin).to(torch.bfloat16))


def test_hadamard_by_hand():
    signs = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    assert hadamard_matrix(4).tolist() == signs
    assert (2 * normalized_hadamard(torch.eye(4), hadamard_matrix(4))).tolist() == signs
    torch.manual_seed(0)
    q, k = torch.randn(2, 9, 128)
    turn = partial(normalized_hadamard, matrix=hadamard_matrix(128))
    torch.testing.assert_close(turn(q) @ turn(k).T, q @ k.T, rtol=0, atol=1e-4)
    torch.testing.assert_close(turn(turn(q)), q, rtol=0, atol=1e-5)
    assert turn(q.to(torch.bfloat16)).dtype == torch.bfloat16
    with pytest.raises(ValueError, match="power-of-two width, not 12"):
        hadamard_matrix(12)
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        mat = hadamard_matrix(128)
        assert mat.dtype == torch.float32
        assert normalized_hadamard(q.to(torch.bfloat16), mat).dtype == torch.bfloat16
    finally:
        torch.set_default_dtype(prev)


def test_qwens_layout_is_another():
    """Negative control: the Qwen family's layout gives T the tail, so at GLM-5.4's sections four dims turn by
    another grid's position. Text, whose grids agree, doesn't show it."""
    positions, inv_freq, axes = torch.tensor([[5], [7], [11]]), compute_inv_freq(64, THETA), glm_mrope_axes(SECTION)

    def qwen(ids):
        # the sine: the tail's angles are too small to move a cosine
        return recompose_frequencies(ids[..., None].float() * inv_freq, SECTION).sin()

    differs = (qwen(positions) != glm_mrope_cos_sin(positions, inv_freq, axes)[1])[0]
    assert differs.nonzero().flatten().tolist() == [24, 27, 30, 31]
    text = torch.tensor([[5], [5], [5]])
    assert torch.equal(qwen(text), glm_mrope_cos_sin(text, inv_freq, axes)[1])


def test_an_image_and_a_videos_frame_groups_place_their_tokens():
    """Two text tokens, a 2 x 3 image, three text tokens, a video's two 1 x 2 frame groups with two timestamp tokens
    between them, one text token. Each group is a grid of its own, T held at its start."""
    layout = {
        "offset": [2, 11, 15], "tokens": [6, 2, 2], "grid": [(1, 4, 6), (1, 2, 4), (1, 2, 4)],
    }
    ids, advance = layout_position_ids(layout, 2, 18)
    assert ids.long().tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 8, 8, 10, 11, 12, 12, 14],
        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7, 8, 8, 10, 11, 12, 12, 14],
        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    ]
    assert advance == layout_extent(layout, 2, 18) == 15


# --- against transformers ----------------------------------------------------


@pytest.mark.parametrize("section", [SECTION, [24, 20, 20], [1, 3, 2], [4, 4, 4]])
def test_axes_match_transformers(hf, section):
    assert torch.equal(glm_mrope_axes(section), hf.GlmLoopRotaryEmbedding.compute_mrope_axes(section))


def _hf_tables(hf, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """transformers' cos and sin for GLM-5.4's own rope config, ``[1, tokens, 64]``."""
    rope = hf.GlmLoopRotaryEmbedding(hf.GlmLoopTextConfig(rope_parameters={
        "mrope_section": SECTION, "partial_rotary_factor": 1.0, "rope_theta": THETA, "rope_type": "default",
    }))
    assert torch.equal(rope.inv_freq, compute_inv_freq(64, THETA))
    return rope(torch.zeros(1, dtype=dtype), positions[:, None])


@pytest.mark.parametrize("dtype", DTYPES)
def test_rotation_matches_transformers(hf, dtype):
    positions = _positions()
    want_cos, want_sin = _hf_tables(hf, positions, dtype)
    cos, sin = glm_mrope_cos_sin(positions, compute_inv_freq(64, THETA), glm_mrope_axes(SECTION))
    # transformers rounds the tables to the activations' dtype, and lays out each angle twice
    cos, sin = cos.to(dtype), sin.to(dtype)
    assert torch.equal(cos, want_cos[0, :, :32]) and torch.equal(sin, want_sin[0, :, :32])
    torch.manual_seed(1)
    q, k = torch.randn(64, 8, 64, dtype=dtype), torch.randn(64, 1, 64, dtype=dtype)
    want_q, want_k = hf.apply_rotary_pos_emb_interleave(q[None], k[None], want_cos, want_sin, unsqueeze_dim=2)
    assert torch.equal(deinterleave_pairs(apply_interleaved_mrope(q, cos, sin)), want_q[0])
    assert torch.equal(deinterleave_pairs(apply_interleaved_mrope(k, cos, sin)), want_k[0])


def _rounds_alike(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    """Whether two transforms of one input are the same numbers but for fp32's rounding of the sums. One product adds in
    another order than transformers' butterflies, which can move a sum that lies between two bf16 values to the other
    one: rare, and never further."""
    if ours.dtype == torch.float32:
        return torch.allclose(ours, theirs, rtol=0, atol=1e-5)
    moved = ours != theirs
    step = torch.finfo(ours.dtype).eps * theirs.float().abs().clamp_min(2 ** -20)
    return moved.float().mean() < 1e-3 and bool(((ours.float() - theirs.float()).abs() <= step)[moved].all())


@pytest.mark.parametrize("dtype", DTYPES)
def test_hadamard_matches_transformers(hf, dtype):
    torch.manual_seed(2)
    x = torch.randn(33, 32, 128, dtype=dtype)
    assert _rounds_alike(normalized_hadamard(x, hadamard_matrix(128)), hf.normalized_hadamard(x))


def test_index_keys_match_transformers_in_its_channel_order(hf):
    """The indexer's bf16 keys, turned, reordered and through the Hadamard, are transformers' values. Without the
    reorder the Hadamard mixes the channels in another order, and the stored values differ."""
    positions = _positions()
    want_cos, want_sin = _hf_tables(hf, positions, torch.bfloat16)
    cos, sin = (t[0, :, :32] for t in (want_cos, want_sin))
    torch.manual_seed(3)
    k = torch.randn(64, 1, 128, dtype=torch.bfloat16)
    turned, rest = apply_interleaved_mrope(k[..., :64], cos, sin), k[..., 64:]
    rot = k[None, ..., :64]
    want, _ = hf.apply_rotary_pos_emb_interleave(rot, rot, want_cos, want_sin, unsqueeze_dim=2)
    want = hf.normalized_hadamard(torch.cat([want[0], rest], dim=-1))
    matrix = hadamard_matrix(128)
    assert _rounds_alike(normalized_hadamard(torch.cat([deinterleave_pairs(turned), rest], dim=-1), matrix), want)
    assert not _rounds_alike(normalized_hadamard(torch.cat([turned, rest], dim=-1), matrix), want)


@pytest.mark.parametrize("seed", range(8))
def test_media_positions_match_transformers(hf, seed):
    """`layout_position_ids` and `layout_extent` over a random prompt's runs, a video's frame groups each a run between
    timestamps, against ``get_rope_index`` and its delta, which take a video as one ``(t, h, w)`` grid."""
    gen = torch.Generator().manual_seed(seed)

    def draw(low, high):
        return int(torch.randint(low, high, (), generator=gen))

    kinds, layout, images, videos = [], {"offset": [], "tokens": [], "grid": []}, [], []

    def text(tokens):
        kinds.extend([0] * tokens)

    def run(kind, h, w):
        tokens = h * w // 4
        for key, value in (("offset", len(kinds)), ("tokens", tokens), ("grid", (1, h, w))):
            layout[key].append(value)
        kinds.extend([kind] * tokens)

    text(draw(1, 9))
    for _ in range(5):
        h, w = 2 * draw(1, 7), 2 * draw(1, 7)
        if draw(0, 2):
            images.append([1, h, w])
            run(1, h, w)
        else:
            groups = draw(1, 5)
            videos.append([groups, h, w])
            for group in range(groups):
                if group:
                    text(draw(3, 8))
                run(2, h, w)
        text(draw(1, 9))
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2)),
        get_vision_position_ids=lambda *args, **kwargs: hf.GlmLoopModel.get_vision_position_ids(None, *args, **kwargs),
    )
    want, delta = hf.GlmLoopModel.get_rope_index(
        model, torch.zeros(1, len(kinds), dtype=torch.long), torch.tensor([kinds]),
        image_grid_thw=torch.tensor(images) if images else None,
        video_grid_thw=torch.tensor(videos) if videos else None,
    )
    ids, advance = layout_position_ids(layout, 2, len(kinds))
    assert torch.equal(ids, want[:, 0].float())
    assert advance == layout_extent(layout, 2, len(kinds)) == len(kinds) + int(delta)
