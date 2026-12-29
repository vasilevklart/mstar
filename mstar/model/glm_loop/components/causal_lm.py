"""Assembled GLM-5.4 text model: the looped stack, the LM head and, with drafting on, the MTP module."""
from __future__ import annotations

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.glm52.components.language_model import build_lm_head
from mstar.model.glm_loop.components.language_model import GlmLoopLanguageModel
from mstar.model.glm_loop.config import GlmLoopModelConfig


class GlmLoopForCausalLM(nn.Module):
    """What `SampledTokenDecoder` runs: ``embed``, the stack, ``logits``."""

    def __init__(self, config: GlmLoopModelConfig, comm_group: CommGroup | None = None) -> None:
        super().__init__()
        self.config = config
        self.model = GlmLoopLanguageModel(config, comm_group=comm_group)
        self.lm_head = build_lm_head(config, comm_group=comm_group)
        self.mtp = None
        if config.mtp_num_draft_tokens > 0:
            from mstar.model.glm_loop.components.mtp import GlmLoopMTPModule

            self.mtp = GlmLoopMTPModule(config, comm_group=comm_group)

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self, embeds: torch.Tensor, label: str = "main", *, position_ids: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hidden states after the final norm, of ``rows`` alone where given. ``position_ids``: ``[3, T]`` mRoPE
        positions, or ``[T]`` for text."""
        del label
        return self.model(embeds, position_ids, rows=rows)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)

    def decode_projections(self) -> list[nn.Module]:
        """The linears whose products of up to 32 rows `low_row_gemm` speeds up, where they hold bf16 weights. It is the
        slower one for o_proj at every row count, and Inductor fuses the shared expert's down with what follows."""
        layers = [*self.model.layers, *(() if self.mtp is None else (self.mtp.transformer_layer,))]
        out = []
        for layer in layers:
            mlp = layer.mlp
            out += [layer.self_attn.fused_qkv_a_proj, layer.self_attn.q_b_proj,
                    getattr(mlp, "shared_expert", mlp).gate_up_proj]
        return out

    def load_weights(self, weights, **kwargs) -> set[str]:
        from mstar.model.glm_loop.weight_loader import load_glm_loop_hf_weights

        loaded = load_glm_loop_hf_weights(self, weights, self.config)
        missing = sorted(set(dict(self.named_parameters())) - loaded)
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters received no checkpoint weights and would serve uninitialized memory: "
                f"{missing[:8]}")
        return loaded
