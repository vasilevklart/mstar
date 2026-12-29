"""GLM-5.4's MLA attention: the shared absorbed MLA (components/mla.py) with 3D mRoPE and DSA, run once a loop cycle.

On the first pass of a layer it adds its latents to ``KV`` and attends its indexer's picks of them. A loop layer's
second pass adds its latents to ``KV_LOOP_SWA`` and attends two banks under one softmax: the first pass's latents at the
first pass's picks, and its own at the last ``loop_swa_window`` positions. A position both banks hold counts twice, once
for each pass's latent. Each bank's attention also gives the log-sum-exp of its scores, and `merge_mla_banks` weighs the
two outputs by them, which is the softmax over both banks at once.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

from mstar.distributed.communication import CommGroup
from mstar.engine.state import add_read, selects
from mstar.model.components.mla import MLAAttention, mla_prep_add
from mstar.model.components.mrope import apply_interleaved_mrope
from mstar.model.glm52.components.indexer import is_full_indexer_layer
from mstar.model.glm_loop.components.indexer import GlmLoopIndexer
from mstar.model.glm_loop.config import INDEX_KEYS, KV, KV_LOOP_SWA, GlmLoopModelConfig
from mstar.utils import mla_prep
from mstar.utils.mla_banks import merge_mla_banks

# The absorbed query leaves its GEMM strided, a head's rows together, and the attention kernel takes it joined to q_pe.
# At 2,048 rows that join takes 7 times as long from a strided input, so past this many rows the GEMM writes row by row.
_STRIDED_ROWS = 64


class StepRopes(NamedTuple):
    """A step's fp32 mRoPE tables: ``cos`` and ``sin``, ``[T, rope_dim / 2]`` each, and the two side by side in
    ``table``, with each token's row of it in ``rows``, as the fused latent prep reads them."""

    cos: torch.Tensor
    sin: torch.Tensor
    table: torch.Tensor
    rows: torch.Tensor


class PickChain:
    """The picks of the last indexer a forward ran, which the layers after it without one attend. Layer 0 runs an
    indexer (`GlmLoopModelConfig`), so each forward writes it before another layer reads it. Picks are ``[rows,
    index_topk]`` on the device, so whoever runs the layers clears the chain at the end of its forward."""

    picks: torch.Tensor | None = None


class GlmLoopMLAAttention(MLAAttention):
    def __init__(
        self,
        config: GlmLoopModelConfig,
        comm_group: CommGroup | None = None,
        layer_idx: int | None = None,
        chain: PickChain | None = None,
    ) -> None:
        super().__init__(config, comm_group, layer_idx, kv_key=KV)
        self.indexer = GlmLoopIndexer(config) if is_full_indexer_layer(config, layer_idx) else None
        self._chain = chain if chain is not None else PickChain()
        # a loop layer's picks from its first pass, held until its second pass attends them
        self._loops = layer_idx in config.loop_layer_ids
        self._first_picks: torch.Tensor | None = None
        self.index = None
        self.loop_state = None

    def bind_state(self, handles: dict) -> None:
        super().bind_state(handles)
        self.index = handles[INDEX_KEYS]
        self.loop_state = handles.get(KV_LOOP_SWA)

    def forward(self, hidden_states: torch.Tensor, ropes: StepRopes, cycle: int = 0) -> torch.Tensor:
        """``cycle``: the pass of the loop, 0 outside it."""
        return super().forward(hidden_states, ropes, cycle=cycle)

    def _rope(self, position_ids, q_pe: torch.Tensor, k_pe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # `position_ids` is what `forward` or `forward_block_row` was given: its rows' cos and sin come first
        cos, sin = position_ids[:2]
        return apply_interleaved_mrope(q_pe, cos, sin), apply_interleaved_mrope(k_pe, cos, sin)

    def _selects(self, **sparse) -> bool:
        # `mla_prep_attend` reads every row of one array, off a table by position: `_prep_and_attend` fuses its own
        return True

    def _prep_and_attend(
        self, fused: torch.Tensor, hidden_states: torch.Tensor, position_ids: StepRopes, cycle: int = 0,
    ) -> torch.Tensor:
        """The norms, the RoPEs and the pass's latent write in two launches (`mla_prep`), then the picks and the
        read."""
        if not (self.mla_fused_prep and fused.is_cuda and fused.dtype == torch.bfloat16):
            return super()._prep_and_attend(fused, hidden_states, position_ids, cycle=cycle)
        q_c = mla_prep.q_norm(fused, self.q_a_layernorm.weight, self.q_a_layernorm.variance_epsilon)
        q = self.q_b_proj(q_c).view(fused.shape[0], self.num_heads, self.qk_head_dim)
        q_pe = mla_prep_add(
            self.loop_state if cycle else self.state, self.layer, fused, q, self.kv_a_layernorm.weight,
            self.kv_a_layernorm.variance_epsilon, position_ids.table, position_ids.rows)
        selection = self._select(hidden_states, q_c, position_ids, cycle=cycle)
        q_nope = torch.einsum("thd,hdl->thl", q[..., : self.qk_nope_head_dim], self.w_kc)
        if len(q_nope) > _STRIDED_ROWS:
            q_nope = q_nope.contiguous()
        if not cycle:
            return self.state.read(self.layer, q_nope, q_pe=q_pe, selected=selection)
        first, first_lse = self.state.read(self.layer, q_nope, q_pe=q_pe, selected=selection, return_lse=True)
        window, window_lse = self.loop_state.read(self.layer, q_nope, q_pe=q_pe, return_lse=True)
        return merge_mla_banks(first, first_lse, window, window_lse)

    def _select(self, hidden_states, q_c, position_ids, cycle: int = 0) -> torch.Tensor | None:
        k = query = None
        if not cycle and self.indexer is not None:
            # the indexer's projections compile with the layer
            picking = selects(self.index)
            k = self.indexer.compute_k(hidden_states, position_ids)
            query = self.indexer.compute_query(q_c, hidden_states, position_ids) if picking else None
        return self._index_pass(k, query, cycle)

    def _select_block_row(self, hidden_states, q_c, position_ids, row, block, rows):
        """A draft picks as the pass over the whole block picks for that row. The block's index keys so far go in first,
        over what the last step's rejected rows left there. So no read of a verify step plans dense attention, which
        costs the host a millisecond with the GPU idle."""
        if not selects(self.index):
            return None
        n, d, heads = hidden_states.shape[0], self.indexer.head_dim, self.indexer.n_heads
        k = self.indexer.compute_k(hidden_states, position_ids)
        keys = rows.setdefault("keys", k.new_zeros(n, block, d))
        keys[:, row] = k
        self.index.add(self.layer, k=keys.view(n * block, d), keep=False)
        q, weights = self.indexer.compute_query(q_c, hidden_states, position_ids)
        queries, scales = q.new_zeros(n, block, heads, d), weights.new_zeros(n, block, heads)
        queries[:, row], scales[:, row] = q, weights
        return self.index.read(
            self.layer, queries.view(n * block, heads, d), weights=scales.view(n * block, heads))

    # What reads the step's plan or the chain stays out of the compiled frame.
    @torch.compiler.disable
    def _index_pass(
        self, k: torch.Tensor | None, query: tuple[torch.Tensor, torch.Tensor] | None, cycle: int,
    ) -> torch.Tensor | None:
        """Add this layer's index keys ``k`` if it has an indexer, and return the positions each row attends: its own
        picks for ``query``, the chain's without an indexer, or None while no row reaches more than ``index_topk``
        positions. A second pass runs no indexer: it takes the first one's picks, which the layer then lets go of."""
        if cycle:
            picks, self._first_picks = self._first_picks, None
            return picks
        if k is not None:
            self.index.add(self.layer, k=k)
            picks = None
            if query is not None:
                q, weights = query
                picks = self.index.read(self.layer, q, weights=weights)
            self._chain.picks = picks
        picks = self._chain.picks
        if self._loops:
            self._first_picks = picks
        return picks

    def _attend_latent(self, q_nope, latent, q_pe, selection, cycle: int = 0):
        """The first pass adds its latents to ``KV`` and attends ``selection`` of them (None: every one up to the row's
        position). The second adds its own to the window and attends both banks under one softmax."""
        if not cycle:
            return super()._attend_latent(q_nope, latent, q_pe, selection)
        ckv, kpe = latent[:, : self.kv_lora_rank], latent[:, self.kv_lora_rank :]
        first, first_lse = self.state.read(self.layer, q_nope, q_pe=q_pe, selected=selection, return_lse=True)
        window, window_lse = add_read(
            self.loop_state, self.layer, q_nope, ckv=ckv, kpe=kpe, q_pe=q_pe, return_lse=True)
        return merge_mla_banks(first, first_lse, window, window_lse)
