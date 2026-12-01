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
from mstar.engine.state import ArrayStep, SubmoduleStep
from mstar.model.components.block_loop_encoder import PackedBlockLoopEncoder
from mstar.model.gemma4.components.vision import cell_order
from mstar.model.gemma4.config import VISION_TOKENS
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
        {"pixel_values": pixels[order].float(), "positions": positions[order].long()},
        [w * h // pooling ** 2], [(1, h, w)],
    )


class VisionEncoderSubmodule(PackedBlockLoopEncoder):
    """The tower: a step's images packed into one call, one attention segment each."""

    # up to 1120 soft tokens an image, 9 patches each
    BLOCK_LOOP_PATCH_BUCKETS = [576, 1152, 2520, 5040, 10080]
    # images pack by concatenation: each is whole cells of contiguous patches
    MAX_BATCH_SIZE = 4

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        self.vision = handles[VISION_TOKENS]

    def _declare(
        self, rows: Sequence[tuple[Any, Mapping[str, Sequence[int]]]], attention: bool = True,
    ) -> SubmoduleStep:
        state = {VISION_TOKENS: ArrayStep()} if attention else {}
        return SubmoduleStep(segments=super()._declare(rows).segments, state=state)

    def prepare_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList, **kwargs: Any,
    ) -> NodeInputs:
        sizes = [h * w for _, h, w in self.grids(fwd_info)]
        return NodeInputs(
            input_seq_len=sum(sizes),
            tensor_inputs={
                "pixel_values": torch.cat(inputs["pixel_values"], dim=0),
                "positions": torch.cat(inputs["positions"], dim=0),
            },
            resource_step_info={"main": sizes},
        )
