"""One physical decoder layer of GLM-5.4, which a loop layer runs once a cycle with the same weights."""
from __future__ import annotations

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.glm52.components.language_model import build_rmsnorm
from mstar.model.glm_loop.components.attention import GlmLoopMLAAttention, PickChain, StepRopes
from mstar.model.glm_loop.components.moe import build_mlp_for_layer
from mstar.model.glm_loop.config import GlmLoopModelConfig


class GlmLoopDecoderLayer(nn.Module):
    def __init__(
        self,
        config: GlmLoopModelConfig,
        layer_idx: int,
        comm_group: CommGroup | None = None,
        fused_add_rmsnorm: bool | None = None,
        chain: PickChain | None = None,
    ) -> None:
        """``fused_add_rmsnorm`` (default: ``kernels: auto``): each all-reduce runs fused into the next residual add
        and RMSNorm, as in GLM-5.2 (`Glm52DecoderLayer`); o_proj and the FFN return partials, and the next norm reduces
        them. ``chain`` holds the picks the stack's layers share."""
        super().__init__()
        self.layer_idx = layer_idx
        self.comm_group = comm_group or CommGroup.trivial()
        self.fused_add_rmsnorm = config.tuned_kernels if fused_add_rmsnorm is None else fused_add_rmsnorm
        self.self_attn = GlmLoopMLAAttention(config, comm_group=comm_group, layer_idx=layer_idx, chain=chain)
        if self.fused_add_rmsnorm:
            self.self_attn.o_proj.reduce_results = False
        self.mlp = build_mlp_for_layer(
            config, layer_idx, comm_group=comm_group, reduce_results=not self.fused_add_rmsnorm)
        self.input_layernorm = build_rmsnorm(config)
        self.post_attention_layernorm = build_rmsnorm(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        ropes: StepRopes,
        residual: torch.Tensor | None = None,
        cycle: int = 0,
        rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns ``(hidden_states, None)``, or fused ``(FFN partial, residual)``, whose sum over the ranks is the
        hidden states (`settle_residual`). It takes the pair the layer before returned; ``residual`` None says
        ``hidden_states`` is whole. ``rows``: every row attends, and the FFN runs on these alone, which it returns."""
        if not self.fused_add_rmsnorm:
            hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), ropes, cycle=cycle)
            if rows is not None:
                hidden_states = hidden_states.index_select(0, rows)
            return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states)), None
        if residual is None:
            residual, hidden_states = hidden_states, self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm.forward_residual(hidden_states, residual, self.comm_group)
        hidden_states = self.self_attn(hidden_states, ropes, cycle=cycle)
        if rows is None:
            hidden_states, residual = self.post_attention_layernorm.forward_residual(
                hidden_states, residual, self.comm_group)
        else:
            residual = self.settle_residual(hidden_states, residual).index_select(0, rows)
            hidden_states = self.post_attention_layernorm(residual)
        return self.mlp(hidden_states), residual

    def forward_block_row(
        self, hidden_states: torch.Tensor, ropes: tuple[torch.Tensor, torch.Tensor], row: int, block: int,
        rows: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """One query per request at ``row`` of a verify step's block, its latents a scratch add
        (`MLAAttention.forward_block_row`). It attends its own picks, as the layer does everywhere else, where vLLM's
        later draft passes attend the first one's. The two part past ``index_topk`` entries, in the drafts alone: the
        stack verifies them."""
        assert not self.fused_add_rmsnorm, "the block-row pass is the MTP layer's, built unfused"
        hidden_states = hidden_states + self.self_attn.forward_block_row(
            self.input_layernorm(hidden_states), ropes, row, block, rows)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))

    def settle_residual(self, hidden_states: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
        """The whole hidden states of the pair `forward` returned."""
        if residual is None:
            return hidden_states
        if self.comm_group.world_size > 1:
            hidden_states = self.comm_group.all_reduce(hidden_states)
        return hidden_states + residual
