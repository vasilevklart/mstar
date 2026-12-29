"""GLM-5.4's DSA indexer: GLM-5.2's projections, with mRoPE on the rope half of each head and an orthonormal Hadamard
rotation of the keys and queries before they are stored and scored."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.model.components.mrope import (
    apply_interleaved_mrope,
    deinterleave_pairs,
    hadamard_matrix,
    normalized_hadamard,
)
from mstar.model.glm_loop.config import GlmLoopModelConfig


class Fp32LayerNorm(nn.LayerNorm):
    """A LayerNorm computed in fp32 and returned in its input's dtype. Its weight and bias stay fp32 through a cast of
    the module, which would otherwise round them."""

    def _apply(self, fn, recurse=True):
        held = {name: param.data for name, param in self.named_parameters(recurse=False)}
        super()._apply(fn, recurse=recurse)
        for name, param in self.named_parameters(recurse=False):
            if param.dtype != torch.float32:
                param.data = held[name].to(device=param.device, dtype=torch.float32)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return F.layer_norm(x.float(), self.normalized_shape, self.weight, self.bias, self.eps).to(x.dtype)


class GlmLoopIndexer(nn.Module):
    """DSA indexer projections for one FULL layer: the key each token stores, and each query row's heads and head
    weights."""

    def __init__(self, config: GlmLoopModelConfig) -> None:
        super().__init__()
        self.n_heads, self.head_dim = config.index_n_heads, config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.k_norm = Fp32LayerNorm(self.head_dim, eps=1e-6)
        # the score's head_dim ** -0.5 and the weights' n_heads ** -0.5: ReLU is linear in a positive scale
        self.weight_scale = self.head_dim ** -0.5 * self.n_heads ** -0.5
        self._build_hadamard(None)

    def _build_hadamard(self, device: torch.device | None) -> None:
        self.register_buffer("hadamard", hadamard_matrix(self.head_dim, device), persistent=False)

    def _apply(self, fn, recurse=True):
        # rebuilt in fp32 after a cast, which would round it, and after a meta build, which leaves it unset
        super()._apply(fn, recurse=recurse)
        if self.hadamard.device.type != "meta":
            self._build_hadamard(self.hadamard.device)
        return self

    def _rotate(self, x: torch.Tensor, ropes: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """mRoPE on the first ``rope_dim`` dims of ``x [T, H, head_dim]``, then the Hadamard. The rotated pairs go in
        with their evens before their odds, the reference's order: it leaves every score as it is, but the Hadamard's
        output is rounded to ``x``'s dtype, and the rounding follows the order."""
        rotated = deinterleave_pairs(apply_interleaved_mrope(x[..., : self.rope_dim], *ropes[:2]))
        return normalized_hadamard(torch.cat([rotated, x[..., self.rope_dim :]], dim=-1), self.hadamard)

    def compute_k(self, hidden_states: torch.Tensor, ropes: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Per-token index key ``[T, head_dim]``, what the key array stores."""
        return self._rotate(self.k_norm(self.wk(hidden_states)).unsqueeze(1), ropes).squeeze(1)

    def compute_query(
        self, q_c: torch.Tensor, hidden_states: torch.Tensor, ropes: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's index query ``[T, n_heads, head_dim]`` in the keys' dtype and its fp32 head weights ``[T,
        n_heads]``. ``q_c`` is the MLA query's normed low-rank projection."""
        q = self._rotate(self.wq_b(q_c).view(-1, self.n_heads, self.head_dim), ropes)
        with torch.autocast(hidden_states.device.type, enabled=False):
            weights = F.linear(hidden_states.float(), self.weights_proj.weight.float()) * self.weight_scale
        return q, weights
