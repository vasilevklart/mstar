"""Gemma 4's image prompts against transformers' ``Gemma4ForConditionalGeneration`` on a tiny random
config: two images, one longer than the window, in a prompt three windows long, every position's
logits compared, then decode steps fed the reference's own tokens.

Ours runs the tower and projection, the scaffold's splice, and the text stack through the declared
arrays' real handles over doubles. The image walk's step names each image's soft tokens as a block
(`image_blocks`, from the splice's mask), and the sliding attention double takes the blocks of the
attention step that step expands to, applying AND(window, OR(causal, same block)) as FlashInfer's
block pass does (``test/integration/test_gemma4_gpu.py`` checks the kernels against the same mask).
The global layers stay causal. Without the blocks the logits leave the reference, which shows the
mask is what this checks."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

from mstar.model.components.sampled_token_decoder import MEDIA_EMBEDS, MEDIA_MASK  # noqa: E402
from mstar.model.gemma4.components.vision import Gemma4VisionTower, cell_order  # noqa: E402
from mstar.model.gemma4.config import KV_CACHE, Gemma4VisionConfig  # noqa: E402
from mstar.model.gemma4.submodules import image_blocks  # noqa: E402
from mstar.model.gemma4.tests.test_reference import TINY, WINDOW, _ours, _step  # noqa: E402
from mstar.model.gemma4.tests.test_vision_reference import VISION, _Within  # noqa: E402
from mstar.model.gemma4.weight_loader import load_vision_tensors  # noqa: E402
from mstar.model.multimodal import splice_media  # noqa: E402
from mstar.model.submodule_base import ARNodeInputs  # noqa: E402

TEXT = dict(TINY, use_bidirectional_attention="vision")
IMAGE, BOI, EOI = 120, 121, 122
# (h, w) in patches: 4 x 3 soft tokens, longer than the window, then 1 x 4
GRIDS = ((12, 9), (3, 12))


def _hf():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    torch.manual_seed(0)
    config = Gemma4Config(
        text_config=dict(TEXT), vision_config=dict(VISION), audio_config=None,
        image_token_id=IMAGE, boi_token_id=BOI, eoi_token_id=EOI,
    )
    model = Gemma4ForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            if name.endswith("norm.weight"):
                tensor.copy_(1 + 0.2 * torch.randn_like(tensor))
            elif name.endswith("layer_scalar"):
                tensor.uniform_(0.3, 1.2)
            elif name.endswith(("std_bias", "position_embedding_table")):
                tensor.normal_()
            elif name.endswith("std_scale"):
                tensor.uniform_(0.5, 1.5)
    return model


def _images() -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Each image's patches, row-major as the processor gives them, and their (x, y) positions."""
    torch.manual_seed(1)
    out = []
    for h, w in GRIDS:
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        out.append((torch.rand(h * w, 3 * VISION["patch_size"] ** 2),
                    torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)))
    return out


def _prompt() -> torch.Tensor:
    """Text, the first image's soft tokens between its sentinels, text, the second's, then text past the
    window."""
    torch.manual_seed(2)
    k = VISION["pooling_kernel_size"]
    text = lambda n: torch.randint(2, 100, (n,))  # noqa: E731
    pieces = [text(3)]
    for h, w in GRIDS:
        pieces += [torch.tensor([BOI]), torch.full((h * w // k ** 2,), IMAGE), torch.tensor([EOI]), text(4)]
    pieces.append(text(3 * WINDOW))
    return torch.cat(pieces)


def _tower(hf) -> Gemma4VisionTower:
    ours = Gemma4VisionTower(Gemma4VisionConfig.from_dict(VISION), TEXT["hidden_size"]).eval()
    state = hf.state_dict()
    load_vision_tensors(ours, ((name, t) for name, t in state.items() if name.startswith(
        ("model.vision_tower.", "model.embed_vision."))))
    within = _Within()
    for layer in ours.layers:
        layer.self_attn.state = within
    return ours


def _soft_tokens(tower: Gemma4VisionTower, images) -> torch.Tensor:
    """Each image through the tower on its own (one segment each), cell-ordered, in prompt order."""
    k = VISION["pooling_kernel_size"]
    out = []
    for (h, w), (pixels, positions) in zip(GRIDS, images, strict=True):
        order = cell_order(w, h, k)
        hidden, cos, sin = tower.embed(pixels[order], positions[order])
        out.append(tower.project(tower.encode(hidden, cos, sin)))
    return torch.cat(out)


@pytest.mark.parametrize("blocks", [True, False], ids=["blocks", "no-blocks"])
def test_an_image_prompt_then_decode_match_transformers(blocks):
    hf = _hf()
    images = _images()
    prompt = _prompt()
    # the reference takes every image padded to the most patches, padding at position -1
    most = max(p.shape[0] for p, _ in images)
    pixels = torch.zeros(len(images), most, images[0][0].shape[1])
    positions = torch.full((len(images), most, 2), -1, dtype=torch.long)
    for i, (p, pos) in enumerate(images):
        pixels[i, :len(p)], positions[i, :len(p)] = p, pos
    with torch.no_grad():
        sequence = prompt
        for _ in range(4):
            out = hf(input_ids=sequence[None], pixel_values=pixels, image_position_ids=positions,
                     mm_token_type_ids=(sequence == IMAGE).long()[None])
            sequence = torch.cat([sequence, out.logits[0, -1].argmax()[None]])
        want = hf(input_ids=sequence[None], pixel_values=pixels, image_position_ids=positions,
                  mm_token_type_ids=(sequence == IMAGE).long()[None]).logits[0]

        text_state = {name: t for name, t in hf.state_dict().items() if name.startswith("model.language_model.")}
        node, rope = _ours(None, TEXT, state=text_state, vision=Gemma4VisionConfig.from_dict(VISION))
        mask = prompt == IMAGE
        soft = _soft_tokens(_tower(hf), images)
        embeds = splice_media(node.model.embed(prompt), mask, soft)
        # the blocks the node names on the image walk's step, as the engine would take them
        declared = node.declare_step("prefill_vision", [7], [ARNodeInputs(
            input_seq_len=len(prompt), input_ids=prompt, tensor_inputs={MEDIA_EMBEDS: soft, MEDIA_MASK: mask},
        )])
        named = declared.state[KV_CACHE].blocks[(7, "main")]
        assert named == ((4, 16), (22, 26))
        got = [_step(node, rope, prompt, 0, walk="prefill_vision", embeds=embeds, blocks=named if blocks else ())]
        for i in range(len(prompt), len(sequence)):
            got.append(_step(node, rope, sequence[i:i + 1], i, walk="decode"))
        got = torch.cat(got)
    if blocks:
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    else:
        # the image's tokens see their block's later tokens on the sliding layers, which a causal mask drops
        assert (got[:len(prompt)] - want[:len(prompt)]).abs().max() > 1e-2


def test_image_blocks_are_the_runs_of_the_mask():
    mask = torch.tensor([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=torch.bool)
    assert image_blocks(mask) == ((1, 3), (5, 6), (7, 10))
    assert image_blocks(torch.zeros(4, dtype=torch.bool)) == ()
    assert image_blocks(torch.ones(3, dtype=torch.bool)) == ((0, 3),)


@pytest.mark.parametrize("bidirectional", ["vision", None])
def test_blocks_are_named_on_the_image_walk_only_where_the_checkpoint_reads_images_whole(bidirectional):
    """A text walk's step names none, and a checkpoint without `use_bidirectional_attention: "vision"` reads
    its images causally (one Window read, which takes no blocks), as transformers does."""
    node, _ = _ours(None, dict(TEXT, use_bidirectional_attention=bidirectional), state=_text_state(),
                    vision=Gemma4VisionConfig.from_dict(VISION))
    mask = torch.tensor([0, 1, 1, 1, 0, 0], dtype=torch.bool)
    image = ARNodeInputs(input_seq_len=6, input_ids=torch.arange(6), tensor_inputs={
        MEDIA_EMBEDS: torch.zeros(3, TEXT["hidden_size"]), MEDIA_MASK: mask,
    })
    on_image = node.declare_step("prefill_vision", [3], [image]).state[KV_CACHE].blocks
    assert on_image == ({(3, "main"): ((1, 4),)} if bidirectional else {})
    text = ARNodeInputs(input_seq_len=6, input_ids=torch.arange(6))
    assert not node.declare_step("prefill_text", [3], [text]).state[KV_CACHE].blocks
    # the image walk's prefill runs uncaptured only where its blocks plan a second pass
    walks = {config.capture_graph_walk for config in node.get_accelerator_graph_configs(torch.device("cpu"))}
    assert ("prefill_vision" in walks) == (bidirectional is None)


def _text_state() -> dict:
    """A random text tower's weights under the checkpoint's names."""
    from mstar.model.gemma4.tests.test_reference import _hf as text_hf

    hf = text_hf(TINY)
    return {f"model.language_model.{k[len('model.'):]}": v for k, v in hf.state_dict().items() if k.startswith("model.")}
