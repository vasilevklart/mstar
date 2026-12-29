"""GLM-5.4's looped text stack: the prelude, two gated passes over the loop's layers, the coda."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.components.mrope import compute_inv_freq, glm_mrope_axes, glm_mrope_cos_sin
from mstar.model.glm52.components.language_model import build_embedding, build_rmsnorm
from mstar.model.glm_loop.components.attention import PickChain, StepRopes
from mstar.model.glm_loop.components.decoder_layer import GlmLoopDecoderLayer
from mstar.model.glm_loop.config import GlmLoopModelConfig


class GlmLoopRotaryEmbedding(nn.Module):
    """The step's mRoPE tables, in fp32 whatever dtype the model runs in. The frequencies are rebuilt in fp32 after
    every move or cast of the module, which would otherwise round them, or leave them unset after a meta build.

    The rotation runs in fp32 on these tables and rounds its output to the hidden states' dtype. The reference
    (transformers' ``GlmLoopRotaryEmbedding``) casts cos and sin to that dtype first, so in bf16 its rotated queries
    and keys differ from these by the tables' rounding. In fp32 the two agree."""

    def __init__(self, config: GlmLoopModelConfig) -> None:
        super().__init__()
        self._dim, self._theta, self._section = config.qk_rope_head_dim, config.rope_theta, config.mrope_section
        self._build(None)

    def _build(self, device: torch.device | None) -> None:
        self.register_buffer("inv_freq", compute_inv_freq(self._dim, self._theta, device), persistent=False)
        axes = glm_mrope_axes(self._section)
        self.register_buffer("axes", axes if device is None else axes.to(device), persistent=False)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self.inv_freq.device.type != "meta":
            self._build(self.inv_freq.device)
        return self

    def forward(self, position_ids: torch.Tensor) -> StepRopes:
        """The tables at ``position_ids``: ``[3, T]`` (T, H, W), or ``[T]`` for text, whose three axes advance
        together."""
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0).expand(3, -1)
        with torch.autocast(position_ids.device.type, enabled=False):
            cos, sin = glm_mrope_cos_sin(position_ids, self.inv_freq, self.axes)
        return StepRopes(cos, sin, torch.cat([cos, sin], dim=-1), torch.arange(cos.shape[0], device=cos.device))


class GlmLoopLanguageModel(nn.Module):
    def __init__(self, config: GlmLoopModelConfig, comm_group: CommGroup | None = None) -> None:
        super().__init__()
        self.config = config
        self.comm_group = comm_group or CommGroup.trivial()
        self.embed_tokens = build_embedding(config, comm_group=comm_group)
        self._chain = chain = PickChain()
        self.layers = nn.ModuleList(
            GlmLoopDecoderLayer(config, layer_idx, comm_group=comm_group, chain=chain)
            for layer_idx in range(config.num_hidden_layers)
        )
        # one a cycle: how much of the pass's update the hidden states take
        self.loop_damp_gates = nn.ModuleList(nn.Linear(config.hidden_size, 1) for _ in range(config.loop_cycles))
        self.norm = build_rmsnorm(config)
        self.rotary_emb = GlmLoopRotaryEmbedding(config)

    def damp(self, cycle: int, hidden_states: torch.Tensor) -> torch.Tensor:
        """``beta [T, 1]`` of pass ``cycle`` from its input. The norm has no weight and takes `F.rms_norm`'s own
        epsilon, not ``rms_norm_eps``."""
        return torch.sigmoid(self.loop_damp_gates[cycle](F.rms_norm(hidden_states, (hidden_states.shape[-1],))))

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor, rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``hidden_states [T, H]`` through the stack and its final norm; ``position_ids`` as
        `GlmLoopRotaryEmbedding.forward` takes them. ``rows``: the only rows the caller reads, which are all it returns;
        the last layer's FFN runs on them alone."""
        ropes = self.rotary_emb(position_ids)
        loop = self.config.loop_layer_ids
        hidden, residual = self._run(range(loop.start), hidden_states, None, ropes)
        # a gate reads and blends whole hidden states, so the pair is settled at each end of a pass
        hidden = self._settle(hidden, residual)
        for cycle in range(self.config.loop_cycles):
            start, beta = hidden, self.damp(cycle, hidden)
            # a copy: the fused add and norm sum into the stream they are started on (`RMSNorm.forward_residual`)
            hidden = self._settle(*self._run(loop, hidden.clone(), None, ropes, cycle))
            hidden = start + beta * (hidden - start)
        last = len(self.layers) - 1
        hidden, residual = self._run(range(loop.stop, last), hidden, None, ropes)
        hidden, residual = self.layers[last](hidden, ropes, residual=residual, rows=rows)
        self._chain.picks = None
        if residual is None:
            return self.norm(hidden)
        return self.norm.forward_residual(hidden, residual, self.comm_group)[0]

    def _run(self, layers: range, hidden, residual, ropes, cycle: int = 0):
        for i in layers:
            hidden, residual = self.layers[i](hidden, ropes, residual=residual, cycle=cycle)
        return hidden, residual

    def _settle(self, hidden: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
        return self.layers[0].settle_residual(hidden, residual)
