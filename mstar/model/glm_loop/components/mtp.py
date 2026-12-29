"""GLM-5.4's MTP (multi-token-prediction) draft module, the checkpoint's layer after the stack."""
from __future__ import annotations

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.glm52.components.indexer import is_full_indexer_layer
from mstar.model.glm52.components.language_model import build_rmsnorm
from mstar.model.glm52.components.mtp import Glm52SharedHead
from mstar.model.glm_loop.components.attention import PickChain, StepRopes
from mstar.model.glm_loop.components.decoder_layer import GlmLoopDecoderLayer
from mstar.model.glm_loop.config import GlmLoopModelConfig


class GlmLoopMTPModule(nn.Module):
    """One draft pass: the next token's embedding fused with the previous hidden state, through a decoder layer that
    runs outside the loop and has an indexer of its own."""

    def __init__(self, config: GlmLoopModelConfig, comm_group: CommGroup | None = None) -> None:
        super().__init__()
        layer_idx = config.num_hidden_layers
        if not is_full_indexer_layer(config, layer_idx):
            raise ValueError(f"the MTP layer {layer_idx} needs an indexer, and the index schedule gives it none")
        self.enorm = build_rmsnorm(config)
        self.hnorm = build_rmsnorm(config)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self._chain = PickChain()
        # no next norm takes the layer's partials, so it reduces its own
        self.transformer_layer = GlmLoopDecoderLayer(
            config, layer_idx, comm_group=comm_group, fused_add_rmsnorm=False, chain=self._chain)
        self.shared_head = Glm52SharedHead(config)

    def fuse(
        self, token_embeds: torch.Tensor, prev_hidden: torch.Tensor, position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """``position_ids``: the tokens' own, ``[T]`` or ``[3, T]``. A token at temporal position 0 follows no hidden
        state, and its embedding goes in as zeros, as vLLM's GLM-5.4 fusion masks it. A row that pairs the hidden
        state at p with the token at p + 1 never holds one."""
        temporal = position_ids[0] if position_ids.dim() == 2 else position_ids
        token_embeds = token_embeds.masked_fill((temporal == 0).unsqueeze(-1), 0)
        return self.eh_proj(torch.cat([self.enorm(token_embeds), self.hnorm(prev_hidden)], dim=-1))

    def forward(
        self, token_embeds: torch.Tensor, prev_hidden: torch.Tensor, position_ids: torch.Tensor,
        ropes: StepRopes, keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The state the caller's ``lm_head`` reads and the next draft pass takes as ``prev_hidden``. ``token_embeds``
        are each row's next token, ``prev_hidden`` the stack's output after its final norm, or the last draft pass's,
        and ``position_ids`` and ``ropes`` the next token's positions and their tables. Every row attends, its latents
        and index key kept adds; past attention only the rows ``keep`` indexes run (all by default), whose outputs it
        returns."""
        hidden, _ = self.transformer_layer(self.fuse(token_embeds, prev_hidden, position_ids), ropes, rows=keep)
        self._chain.picks = None
        return self.shared_head(hidden)

    def forward_block_row(
        self, token_embeds: torch.Tensor, prev_hidden: torch.Tensor, position_ids: torch.Tensor,
        ropes: tuple[torch.Tensor, torch.Tensor], row: int, block: int, rows: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """`forward` for one draft pass, a row per request at ``row`` of the verify step's block
        (`GlmLoopDecoderLayer.forward_block_row`); ``rows`` carries the block's latents and
        index keys from one pass to the next."""
        return self.shared_head(self.transformer_layer.forward_block_row(
            self.fuse(token_embeds, prev_hidden, position_ids), ropes, row, block, rows))
