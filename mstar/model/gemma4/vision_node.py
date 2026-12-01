"""Gemma 4's vision encoder node and image intake.

Intake runs transformers' ``Gemma4ImageProcessor`` (aspect-preserving resize to at most
``max_soft_tokens * k * k`` patches, rescale only; the tower maps to [-1, 1]), drops its padding
patches and orders each image's patches cell by cell (`cell_order`), so the tower pools by
reshaping and a step's images pack by concatenation. Each image is one attention segment.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.state import ArrayStep, SubmoduleStep, kernel_setting
from mstar.model.components.block_loop_encoder import PackedBlockLoopEncoder
from mstar.model.gemma4.components.vision import cell_order
from mstar.model.gemma4.config import PIXEL_POSITIONS, PIXELS, VISION_ATTN, VISION_TOKENS
from mstar.model.multimodal_decoder import PreparedMedia
from mstar.model.submodule_base import NodeInputs


def prepare_image(image: torch.Tensor, processor, pooling: int) -> PreparedMedia:
    """``image``: uint8 ``(3, H, W)``. Its real patches, cell-ordered, and their (x, y) positions;
    one run of ``patches / k^2`` soft tokens, whose grid is ``(1, h, w)`` in patches."""
    out = processor(images=[image.permute(1, 2, 0).numpy()], return_tensors="pt", input_data_format="channels_last")
    pixels, positions = out["pixel_values"][0], out["image_position_ids"][0]
    real = (positions >= 0).all(-1)
    pixels, positions = pixels[real], positions[real]
    w, h = int(positions[:, 0].max()) + 1, int(positions[:, 1].max()) + 1
    if w * h != pixels.shape[0] or w % pooling or h % pooling:
        raise ValueError(f"the processor gave {pixels.shape[0]} patches for a {w} x {h} grid")
    order = cell_order(w, h, pooling)
    return PreparedMedia(
        {PIXELS: pixels[order].float(), PIXEL_POSITIONS: positions[order].long()},
        [w * h // pooling ** 2], [(1, h, w)],
    )


class VisionEncoderSubmodule(PackedBlockLoopEncoder):
    """The tower: a step's images packed into one call, one attention segment each."""

    # An image is resized to fill 280 soft tokens of 9 patches (2,520), fewer only where its aspect
    # ratio leaves part of the 48 px grid empty; the top bucket holds four.
    BLOCK_LOOP_PATCH_BUCKETS = [576, 1152, 2520, 5040, 10080]
    # images pack by concatenation: each is whole cells of contiguous patches
    MAX_BATCH_SIZE = 4
    # As Qwen3.5's tower: compiled whole, `forward_batched` would recompile for every batch size.
    # The block loop replays as a captured region; patch embed and the projection run around it.
    disable_torch_compile = True

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.vision = handles[VISION_TOKENS]

    def _declare(
        self, rows: Sequence[tuple[Any, Mapping[str, Sequence[int]]]], attention: bool = True,
    ) -> SubmoduleStep:
        state = {VISION_TOKENS: ArrayStep()} if attention else {}
        return SubmoduleStep(segments=super()._declare(rows).segments, state=state)

    def max_segments_per_step(self) -> int:
        return kernel_setting(self.vision, VISION_ATTN, "max_segments_per_step")

    def prepare_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList, **kwargs: Any,
    ) -> NodeInputs:
        sizes = [h * w for _, h, w in self.grids(fwd_info)]
        return NodeInputs(
            input_seq_len=sum(sizes),
            tensor_inputs={
                "pixel_values": torch.cat(inputs[PIXELS], dim=0),
                "positions": torch.cat(inputs[PIXEL_POSITIONS], dim=0),
            },
            resource_step_info={"main": sizes},
        )
