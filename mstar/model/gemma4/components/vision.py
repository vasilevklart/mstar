"""Gemma 4's vision tower: a ViT over 16 px patches, pooled k x k into soft tokens, then projected
to the text width. Ported from transformers' ``modeling_gemma4.py`` (Apache-2.0).

Per patch: ``input_proj`` of the pixels mapped to [-1, 1], plus a learned x and a y position
embedding. Each of the layers: four sandwich RMSNorms (plain ``weight``) around attention and a
gelu-tanh MLP. Attention is bidirectional within an image, at scale 1, with q and k RMS-normed
with a weight and v without, and 2D RoPE: the first half of each head rotates by the patch's x,
the second by its y (rotate-half within each half, theta 100). Then each k x k block of patches
averages into one soft token (row-major over the pooled grid), scaled by ``sqrt(hidden)`` and
standardized in fp32, and ``embed_vision`` RMS-normalizes (no weight) and projects them.

The tower runs only an image's real patches, where the reference pads every image to the same
patch count and masks the padding out of attention and pooling: the same result.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.model.components import RMSNorm
from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.norm import rms_norm_no_weight
from mstar.model.gemma4.config import VISION_TOKENS, Gemma4VisionConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Gemma4VisionRope(nn.Module):
    """The 2D rotation's cos/sin per patch: x angles on the first half of a head, y on the
    second, each half rotate-half over itself. Frequencies stay fp32 through the engine's cast."""

    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self._quarter = config.head_dim // 4
        self._theta = config.rope_theta
        self.register_buffer("inv_freq", self._inv_freq(None), persistent=False)

    def _inv_freq(self, device) -> torch.Tensor:
        spatial = 2 * self._quarter
        return 1.0 / (self._theta ** (torch.arange(0, spatial, 2, dtype=torch.float, device=device) / spatial))

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self.inv_freq = self._inv_freq(self.inv_freq.device)
        return result

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """``positions``: ``(patches, 2)`` (x, y). Returns cos and sin, ``(patches, head_dim)``."""
        angles = positions[..., None].float() * self.inv_freq  # (patches, 2, head_dim // 4)
        ax, ay = angles[:, 0], angles[:, 1]
        cos = torch.cat([ax.cos(), ax.cos(), ay.cos(), ay.cos()], dim=-1)
        sin = torch.cat([ax.sin(), ax.sin(), ay.sin(), ay.sin()], dim=-1)
        return cos.to(dtype), sin.to(dtype)


def _rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x``: ``(patches, heads, head_dim)``; each half of a head rotate-half over itself."""
    half = x.shape[-1] // 2
    cos, sin = cos[:, None, :], sin[:, None, :]
    parts = []
    for lo, hi in ((0, half), (half, 2 * half)):
        xp = x[..., lo:hi]
        parts.append(xp * cos[..., lo:hi] + _rotate_half(xp) * sin[..., lo:hi])
    return torch.cat(parts, dim=-1)


class Gemma4VisionAttention(nn.Module):
    def __init__(self, config: Gemma4VisionConfig, layer: int):
        super().__init__()
        self.num_heads, self.head_dim = config.num_attention_heads, config.head_dim
        width = self.num_heads * self.head_dim
        self.eps = config.rms_norm_eps
        # q, k and v in one GEMM; the checkpoint's separate projections load into its rows
        self.qkv = FusedColumnLinear(config.hidden_size, {"q": width, "k": width, "v": width}, bias=False)
        self.o_proj = nn.Linear(width, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.k_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.layer = layer
        self.state = None

    def bind_state(self, handles: dict) -> None:
        self.state = handles.get(VISION_TOKENS)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = hidden.shape[0]
        q, k, v = self.qkv(hidden).view(n, 3, self.num_heads, self.head_dim).unbind(1)
        q = _rope_2d(self.q_norm(q), cos, sin)
        k = _rope_2d(self.k_norm(k), cos, sin)
        v = rms_norm_no_weight(v, self.eps)
        self.state.add(self.layer, k=k, v=v)
        out = self.state.read(self.layer, q)
        return self.o_proj(out.reshape(n, -1))


class Gemma4VisionMLP(nn.Module):
    def __init__(self, config: Gemma4VisionConfig):
        super().__init__()
        self.gate_up = FusedColumnLinear(
            config.hidden_size, {"gate": config.intermediate_size, "up": config.intermediate_size}, bias=False,
        )
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self._inter = config.intermediate_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).split(self._inter, dim=-1)
        return self.down_proj(F.gelu(gate, approximate="tanh") * up)


class Gemma4VisionLayer(nn.Module):
    def __init__(self, config: Gemma4VisionConfig, layer: int):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.self_attn = Gemma4VisionAttention(config, layer)
        self.mlp = Gemma4VisionMLP(config)
        self.input_layernorm = RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=eps)
        self.pre_feedforward_layernorm = RMSNorm(hidden, eps=eps)
        self.post_feedforward_layernorm = RMSNorm(hidden, eps=eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), cos, sin))
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class Gemma4VisionTower(nn.Module):
    """``embed`` / ``encode`` / ``project``, as `PackedBlockLoopEncoder` drives a tower."""

    def __init__(self, config: Gemma4VisionConfig, text_hidden_size: int):
        super().__init__()
        if config.use_clipped_linears:
            raise NotImplementedError("Gemma 4's clipped vision linears aren't ported")
        if not config.standardize or config.hidden_activation != "gelu_pytorch_tanh":
            raise NotImplementedError(
                f"this Gemma 4 vision tower standardizes and runs gelu-tanh; got standardize={config.standardize}, "
                f"hidden_activation={config.hidden_activation!r}"
            )
        self.config = config
        hidden = config.hidden_size
        self.input_proj = nn.Linear(3 * config.patch_size ** 2, hidden, bias=False)
        self.position_embedding_table = nn.Parameter(torch.zeros(2, config.position_embedding_size, hidden))
        self.rope = Gemma4VisionRope(config)
        self.layers = nn.ModuleList(Gemma4VisionLayer(config, i) for i in range(config.num_hidden_layers))
        # parameters, not buffers, so the checkpoint loader reaches them
        self.std_bias = nn.Parameter(torch.zeros(hidden), requires_grad=False)
        self.std_scale = nn.Parameter(torch.ones(hidden), requires_grad=False)
        self.embedding_projection = nn.Linear(hidden, text_hidden_size, bias=False)
        self._root = hidden ** 0.5
        self._eps = config.rms_norm_eps
        self._cell = config.pooling_kernel_size ** 2

    def embed(
        self, pixel_values: torch.Tensor, positions: torch.Tensor, **_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``pixel_values``: ``(patches, 3 * patch ** 2)`` in [0, 1]; ``positions``: ``(patches, 2)``."""
        x = self.input_proj((2 * (pixel_values - 0.5)).to(self.input_proj.weight.dtype))
        table = self.position_embedding_table
        x = x + (F.embedding(positions[:, 0], table[0]) + F.embedding(positions[:, 1], table[1]))
        cos, sin = self.rope(positions, x.dtype)
        return x, cos, sin

    def encode(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden = layer(hidden, cos, sin)
        return hidden

    def project(self, hidden: torch.Tensor, **_: torch.Tensor) -> torch.Tensor:
        """Each run of ``k * k`` patches (`cell_order`) averaged into a soft token in fp32 and
        rounded to the tower's dtype, as the reference's pooler returns it, then scaled,
        standardized in fp32, and projected."""
        pooled = hidden.float().view(-1, self._cell, hidden.shape[-1]).mean(1).to(hidden.dtype).float() * self._root
        pooled = ((pooled - self.std_bias.float()) * self.std_scale.float()).to(hidden.dtype)
        return self.embedding_projection(rms_norm_no_weight(pooled, self._eps))


def cell_order(grid_w: int, grid_h: int, k: int) -> torch.Tensor:
    """The patches of a ``grid_w`` x ``grid_h`` image (the processor's row-major order) reordered
    so the ``k * k`` patches of each pooled cell sit together, cells in the reference's soft-token
    order (row-major over the pooled grid). Attention within an image is bidirectional and carries
    positions explicitly, so the order of its patches changes nothing else."""
    y, x = torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing="ij")
    cell = (x // k + (grid_w // k) * (y // k)).reshape(-1)
    return torch.argsort(cell, stable=True)
