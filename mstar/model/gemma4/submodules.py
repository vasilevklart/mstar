"""Gemma 4's LLM node on the shared decoder scaffold (`DeclaredTokenDecoder`).

What is Gemma 4's own: the step writes two arrays, the sliding layers' (the
scaffold's ``KV_CACHE``, which keeps the positions) and the global layers'
(``GLOBAL_KV``), and the global layers' RoPE is built in the forward from the
step's positions (`ProportionalRope`). An image prompt's step names each
image's tokens as a block of its row on the sliding array, which its media
walk's `BlockWindow` read lets see one another.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import torch

from mstar.engine.accelerator_graph_config import AcceleratorGraphConfig
from mstar.engine.state import ArrayStep, SampleStep, Segment, SubmoduleStep, positions
from mstar.model.components.sampled_token_decoder import MEDIA_MASK, DeclaredTokenDecoder
from mstar.model.gemma4.config import GLOBAL_KV
from mstar.model.submodule_base import ARNodeInputs, ModelInputsFromEngine


def image_blocks(mask: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """Each run of the tokens ``mask`` marks, as ``(start, end)``: one image's soft tokens, as transformers groups
    them (`get_block_sequence_ids_for_mask`). Its sentinels keep two images apart."""
    edges = torch.diff(mask.to(torch.int8), prepend=mask.new_zeros(1, dtype=torch.int8),
                       append=mask.new_zeros(1, dtype=torch.int8))
    bounds = edges.nonzero().flatten().tolist()
    return tuple(zip(bounds[0::2], bounds[1::2], strict=True))


class LLMSubmodule(DeclaredTokenDecoder):
    # Tokens a chunked prefill step runs (`Gemma4Model.get_chunking_policies`), as Qwen3.5's and
    # Ripple's nodes do, so no prompt step holds the decode rows beside it past this.
    MAX_BATCH_TOKENS = 2048
    # Qwen3.5's ladder up to the budget: powers of two, and 1152-1792 so a prompt a little past
    # 1024 tokens doesn't pad to 2048.
    PREFILL_TOKEN_BUCKETS = [32, 64, 128, 256, 512, 1024, 1152, 1280, 1536, 1792, 2048]
    # A mixed step's decode rows (up to the largest mixed capture batch) leave its chunk at least
    # `min_chunk_tokens`, so it can pass the budget by that many: Qwen3.5's slack rung.
    MIXED_TOKEN_BUCKETS = [
        32, 64, 128, 256, 512, 1024, 2048, MAX_BATCH_TOKENS + DeclaredTokenDecoder.MIXED_CAPTURE_BATCH_SIZES[-1],
    ]

    def __init__(self, model: torch.nn.Module, config: Any, encoders=()):
        super().__init__(model, config, encoders)
        # an image's tokens see one another only where the checkpoint says so (`Gemma4Model.declare_state`, whose
        # image walk then reads through a BlockWindow); otherwise they read causally, as the reference does
        self._image_blocks = bool(self._media_walks) and config.text.use_bidirectional_attention == "vision"

    def get_accelerator_graph_configs(
        self, device: torch.device, tp_world_size: int = 1,
    ) -> list[AcceleratorGraphConfig]:
        # An image prompt's step plans a second attention pass for its blocks, from the step's own blocks, which
        # FlashInfer plans eagerly (`FlashInferManager._plan_blocks`): its walks don't capture.
        configs = super().get_accelerator_graph_configs(device, tp_world_size)
        if not self._image_blocks:
            return configs
        return [config for config in configs if config.capture_graph_walk not in self._media_walks]

    def declare_step(
        self,
        graph_walk: str,
        request_ids: list[str],
        inputs: list[ARNodeInputs],
        per_request_info: Mapping[int, Any] | None = None,
        **kwargs,
    ) -> SubmoduleStep:
        step = super().declare_step(graph_walk, request_ids, inputs, per_request_info, **kwargs)
        if not self._image_blocks or graph_walk not in self._media_walks:
            return step
        # a media row is a whole prompt (the media walks don't chunk), so each image lies in its step
        blocks = {
            (rid, "main"): row_blocks for rid, inp in zip(request_ids, inputs, strict=True)
            if (mask := inp.tensor_inputs.get(MEDIA_MASK)) is not None and (row_blocks := image_blocks(mask))
        }
        if not blocks:
            return step
        kv = dataclasses.replace(step.state[self.KV_CACHE], blocks=blocks)
        return dataclasses.replace(step, state={**step.state, self.KV_CACHE: kv})

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        return SubmoduleStep(
            segments=segments,
            state={
                self.KV_CACHE: ArrayStep(advance=advance),
                GLOBAL_KV: ArrayStep(),
                self.SAMPLER: SampleStep(prompt_tokens=prefill_tokens),
            },
        )

    def decoder_kwargs(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, num_tokens: int, **tensors: torch.Tensor,
    ) -> dict[str, Any]:
        # under a graph lease the buffer runs to the bucket's length
        return {"positions": positions(self.kv)[:num_tokens]}
