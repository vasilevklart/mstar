"""The GLM-5 family's vision tower and its vision_encoder node (GLM-5.3-Flash, GLM-5.4): a ViT over packed patches, a
2x2 patch merge and the SwiGLU projector onto the LLM's width.

Ported from transformers' ``modeling_glm5_next.py`` (Apache-2.0), whose tower ``modeling_glm_loop.py`` shares. The
patch embedding, the axial 2D rope and the ragged attention are the shared Qwen3-VL family's (``qwen3_vit``); this
tower adds RMSNorm blocks with QK norm, SwiGLU MLPs clamped at ``swiglu_limit`` where the checkpoint sets one, and no
learned position table.

Images arrive packed: ``pixel_values`` is ``[total_patches, C * T * P * P]`` in spatial-merge-block order, as the
checkpoints' processor patchifies them, and ``position_ids`` gives each patch's ``(h, w)``. The node runs on the VLM
scaffold's media walk (``prefill_vision``): it reads byte patches and sends the LLM one row per ``<|image|>`` pad of the
prompt, in prompt order. Each image, and each two-frame group of a video, is its own attention segment.
"""
from __future__ import annotations

from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import nn

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.model.components.block_loop_encoder import PackedBlockLoopEncoder
from mstar.model.components.norm import RMSNorm
from mstar.model.components.qwen3_vit import (
    VisionAttention,
    VisionPatchEmbed,
    VisionRotaryEmbedding,
    ViTConfig,
    vision_position_ids,
    vision_seq_lengths,
)
from mstar.model.keys import VISION_ATTN, VISION_TOKENS
from mstar.model.multimodal import BytePatchNormalizer, normalize_byte_patches
from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs


class GlmVisionConfig(ViTConfig, Protocol):
    """What the tower and its node read off a model's vision config."""

    depth: int
    spatial_merge_size: int
    # the LLM's width
    out_hidden_size: int
    projection_intermediate_size: int
    rms_norm_eps: float
    # silu(gate.clamp(max=limit)) * up.clamp(-limit, limit), in the blocks and the projector; None or 0 clamps nothing
    swiglu_limit: float | None


def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float | None) -> torch.Tensor:
    """``silu(gate) * up``, with ``gate`` clamped to at most ``limit`` and ``up`` to ``[-limit, limit]`` where there is
    one: None, or as in the reference 0 or less, clamps nothing."""
    if limit is not None and limit > 0:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return F.silu(gate) * up


class GlmVisionMLP(nn.Module):
    def __init__(self, config: GlmVisionConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.limit = config.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x), self.limit))


class GlmVisionAttention(VisionAttention):
    """The shared ragged attention with an RMSNorm over each head of q and k, through ``array`` at ``layer``."""

    def __init__(self, config: GlmVisionConfig, attn_key: str, layer: int, array: str = VISION_TOKENS):
        super().__init__(config, attn_key, array=array, layer=layer)
        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def norm_qk(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q_norm(q), self.k_norm(k)


class GlmVisionBlock(nn.Module):
    def __init__(self, config: GlmVisionConfig, attn_key: str, layer: int, array: str = VISION_TOKENS):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GlmVisionAttention(config, attn_key, layer, array)
        self.mlp = GlmVisionMLP(config)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cos, sin)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class GlmPatchMerge(nn.Conv2d):
    """The ``m x m`` patch merge, a conv whose kernel is its stride, run as the one GEMM it is: each block of
    ``m * m`` consecutive patches (the processor's block-major order) to one ``out_hidden_size`` row. Its
    parameters are the conv's, so the checkpoint loads as is."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.kernel_size[0]
        # [blocks, m, m, C] -> [blocks, C * m * m], the conv weight's (C, kh, kw) order
        blocks = x.view(-1, m, m, self.in_channels).permute(0, 3, 1, 2).reshape(-1, self.in_channels * m * m)
        return F.linear(blocks, self.weight.view(self.out_channels, -1), self.bias)


class GlmVisionProjector(nn.Module):
    """The patch merger: a linear, LayerNorm and GELU, then a SwiGLU at the LLM's width."""

    def __init__(self, config: GlmVisionConfig):
        super().__init__()
        dim, inner = config.out_hidden_size, config.projection_intermediate_size
        self.proj = nn.Linear(dim, dim, bias=False)
        self.post_projection_norm = nn.LayerNorm(dim, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(dim, inner, bias=False)
        self.up_proj = nn.Linear(dim, inner, bias=False)
        self.down_proj = nn.Linear(inner, dim, bias=False)
        self.limit = config.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.post_projection_norm(self.proj(x)))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x), self.limit))


class GlmVisionModel(nn.Module):
    """``[total_patches, C * T * P * P]`` in, ``[total_patches / m ** 2, out_hidden_size]`` out, as the three stages
    `PackedBlockLoopEncoder` runs: ``embed``, the block loop ``encode``, and ``project``. ``array`` is the model's
    declared array of patches, and ``model_name`` the model an error names."""

    def __init__(self, config: GlmVisionConfig, array: str = VISION_TOKENS, model_name: str = "GLM"):
        super().__init__()
        self.config = config
        self.model_name = model_name
        self.patch_embed = VisionPatchEmbed(config)
        # its frequencies stay fp32 through the engine's cast of the module
        self.rotary_pos_emb = VisionRotaryEmbedding(config, keep_fp32=True)
        self.blocks = nn.ModuleList(GlmVisionBlock(config, VISION_ATTN, layer, array) for layer in range(config.depth))
        self.post_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        m = config.spatial_merge_size
        self.downsample = GlmPatchMerge(config.hidden_size, config.out_hidden_size, kernel_size=m, stride=m)
        self.merger = GlmVisionProjector(config)

    def forward(self, pixel_values: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        hidden, cos, sin = self.embed(pixel_values, position_ids)
        return self.project(self.encode(hidden, cos, sin))

    def embed(
        self, pixel_values: torch.Tensor, position_ids: torch.Tensor, **_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The patch embedding and each patch's rope, in the hidden states' dtype (which the captured block loop's
        buffers hold); the blocks apply it in fp32."""
        hidden = self.patch_embed(pixel_values)
        cos, sin = self.rotary_pos_emb(position_ids)
        return hidden, cos.to(hidden.dtype), sin.to(hidden.dtype)

    def encode(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """The block loop, ``[patches, hidden]`` in and out: the part a captured region holds."""
        for block in self.blocks:
            hidden = block(hidden, cos, sin)
        return hidden

    def project(self, hidden: torch.Tensor, **_: torch.Tensor) -> torch.Tensor:
        """The final norm, the patch merge and the projector: one LLM-width row per ``m ** 2`` patches."""
        return self.merger(self.downsample(self.post_layernorm(hidden)))

    def load_weights(self, weights, prefix: str) -> set[str]:
        """Copy the checkpoint's tensors under ``prefix`` in; returns the parameter names loaded. The checkpoint
        stores the fused qkv as this tower does, so every name maps one to one."""
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if not name.startswith(prefix):
                continue
            local = name[len(prefix):]
            param = params.get(local)
            if param is None:
                raise KeyError(f"{self.model_name}'s vision tower has no parameter for checkpoint tensor {name!r}")
            if param.shape != tensor.shape:
                raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)}, tower {tuple(param.shape)}")
            with torch.no_grad():
                param.copy_(tensor.to(param.dtype))
            loaded.add(local)
        return loaded


class GlmVisionEncoderSubmodule(PackedBlockLoopEncoder):
    """The tower's block loop replays as a captured region per patch bucket; the patch embed and the merge and
    projector run eagerly around it. A step's requests pack into one replay (`PackedBlockLoopEncoder`)."""

    # A replay's patch counts. An image of the processor's default 8000-token budget is 32000 patches, past the
    # top one, so it runs the block loop eagerly.
    BLOCK_LOOP_PATCH_BUCKETS = [256, 512, 1024, 2048, 4096, 8192, 16384]
    # Requests per step: their patches and position ids pack by concatenation, and the output is cut back apart
    # by `spatial_merge_size`.
    MAX_BATCH_SIZE = 8
    # Eager outside the captured block loop; the engine's compile of the whole forward would guard on each
    # step's request count.
    disable_torch_compile = True
    # The tower is built bf16 and runs without autocast (the model's ``get_node_precision``), where the engine
    # hands a region float32 buffers: the block loop's hold what `embed` hands it.
    BLOCK_LOOP_DTYPE = torch.bfloat16

    # the processors' smallest run, ``min_image_tokens``
    MIN_RUN_TOKENS = 16

    def __init__(
        self, model: torch.nn.Module, config: GlmVisionConfig, output: str, pixel_normalizer: BytePatchNormalizer,
    ):
        super().__init__(model, config, output)
        # turns byte patches into the processor's normalized pixels; on the tower's device already, so no step
        # copies it there
        self._pixel_normalizer = pixel_normalizer

    @classmethod
    def max_segments(cls, config: GlmVisionConfig) -> int:
        """Segments a captured block loop's plan holds: the top bucket's patches in runs of the smallest image. A
        video's frame groups may be smaller; a step with more segments runs the block loop eagerly
        (`PackedBlockLoopEncoder._fits_capture`)."""
        return cls.BLOCK_LOOP_PATCH_BUCKETS[-1] // (cls.MIN_RUN_TOKENS * config.spatial_merge_size ** 2)

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs: Any,
    ) -> NodeInputs:
        # a video's runs are its frame groups, each a one-frame grid
        grid = self.grids(fwd_info)
        patches = sum(t * h * w for t, h, w in grid)
        pixels = torch.cat(inputs["pixel_values"], dim=0)
        if pixels.shape[0] != patches:
            # fails this request alone, before a replay would read past its patches
            raise ValueError(f"{pixels.shape[0]} vision patches for the layout's {patches}")
        return NodeInputs(
            input_seq_len=patches,
            tensor_inputs={
                "pixel_values": pixels,
                # host values from the layout; `preprocess` packs and uploads them
                "position_ids": vision_position_ids(grid, self.config.spatial_merge_size),
            },
            # each image and frame group attends to itself alone
            resource_step_info={"main": vision_seq_lengths(grid)},
        )

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[NodeInputs],
    ) -> dict[str, Any]:
        out = super().preprocess(graph_walk, engine_inputs, inputs)
        out["pixel_values"] = normalize_byte_patches(out["pixel_values"], self._pixel_normalizer)
        return out


def video_frames_text(timestamps: list[float], image_pad: str) -> str:
    """A video's frame groups as the checkpoints' processor writes them inside ``<|begin_of_video|>`` and
    ``<|end_of_video|>``: each group one ``image_pad``, which intake expands to the group's tokens, between the
    image sentinels, then its time."""
    return "".join(f"<|begin_of_image|>{image_pad}<|end_of_image|>{t:.1f} seconds" for t in timestamps)


def frame_group_timestamps(frames_indices: list[int], fps: float | None, groups: int) -> list[float]:
    """Seconds per frame group, as ``Glm5NextProcessor.replace_video_token`` takes them: every second sampled
    frame's time, the first ``groups`` of them, the last repeated if they run short; 24 fps when the video's is
    unknown."""
    fps = 24 if fps is None else fps
    times = [int(i) / fps for i in frames_indices][::2][:groups]
    while len(times) < groups:
        times.append(times[-1] if times else 0)
    return times
