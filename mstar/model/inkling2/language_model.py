"""Inkling 2's text stack: the 48-layer Small, and the looped 24-layer Mini.

Ported from Transformers' ``modeling_inkling2_loop.py`` (Apache-2.0), with the parameters named as the Thinking
Machines checkpoints name them. Per layer:

- Attention with a gated output, a per-query sink logit and a relative-position bias that each query mixes from a
  bank of bias-versus-distance profiles. Queries and keys are L2-clipped, values RMS-normed. Keys and values pass a
  short causal convolution over the last ``sconv_kernel_size`` tokens: static taps on the sliding layers, per-token
  taps on the global ones.
- A top-k MoE with softcapped SwiGLU experts, routed by a sigmoid gate in fp32.
- A short causal convolution after the attention and after the MoE.

Every ``n_layers_per_attn_res_block`` layers the residual stream restarts: the block's input joins the *block states*,
and each sublayer reads a learned softmax mix of the block states and its own stream (the attention residual).

The loop (Mini): layers ``[loop_start, loop_end)`` run ``loop_passes`` times on the same weights. Every pass restarts
from the hidden state and the block states *before* the loop. Passes after the first also read *messages*: per loop
layer, four learned queries mix the previous pass's block states and its output into one message each for the query,
key, value and MoE inputs, and a low-rank tanh gate (the checkpoint's ``controllers``) writes each into its input as
``(1 - forget) * input + gain * message``. Only the last pass's output continues to the layers after the loop.

A token's keys, values and conv inputs differ from pass to pass, so each *visit* of a layer keeps its own history
(`Inkling2Config.visit`): 48 visits on Mini from 24 layers of weights.

The stack is written over packed tokens, (tokens, hidden), and reaches everything that crosses tokens (attention and
the conv histories) through a `LoopState`: `DenseState` for a reference run, the engine's handles when served.
"""
from __future__ import annotations

import math
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn

from mstar.model.inkling2.config import CONV_ATTN, CONV_K, CONV_MLP, CONV_V, Inkling2Config
from mstar.model.inkling2.quant import dequantize_mxfp8, dequantize_nvfp4, e2m1_pair_table, e4m3_table


class LoopState(Protocol):
    """What the stack needs from whoever keeps each request's history. Tokens are packed, each request's in order."""

    def token_positions(self) -> torch.Tensor:
        """Each token's position in its request, (tokens,) int64."""

    def attend(
        self, visit: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, rel_logits: torch.Tensor,
        sinks: torch.Tensor, window: int | None, scale: float,
    ) -> torch.Tensor:
        """Append ``k`` and ``v`` (tokens, kv_heads, head_dim) to ``visit``'s history, then attend ``q`` (tokens,
        q_heads, head_dim) over what each query's mask reaches (its request's keys at distance 0 to ``window`` - 1,
        or every earlier key). The score of the key at distance d gains ``rel_logits[t, h, d]`` for d below the
        table's extent, and each query's softmax carries one more logit, ``sinks[t, h]``, whose value is zero."""

    def history(self, name: str, visit: int, x: torch.Tensor) -> torch.Tensor:
        """``x`` (tokens, channels) with each token's predecessors in its request, (tokens, channels, kernel): index
        ``lag`` holds the input ``lag`` tokens back, zero before the request's start. Keeps the last ``kernel - 1``
        inputs of ``visit``'s conv ``name`` for the next step."""


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(dtype)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Each vector scaled down to ``threshold`` where its L2 norm is larger."""
    dtype = x.dtype
    x = x.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return (x * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(dtype)


class RMSNorm(nn.Module):
    """Computes in fp32 and returns its input's dtype."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class ScaledL2Clip(nn.Module):
    """`l2_clip` after a learned per-head scale; with ``log_scaling``, then scaled up logarithmically past the floor
    position."""

    def __init__(self, config: Inkling2Config, heads: int, dim: int, threshold: float, log_scaling: bool):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(heads, dim))
        self.threshold = threshold
        self.log_scaling = log_scaling
        self.alpha, self.floor = config.log_scaling_alpha, config.log_scaling_n_floor

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = l2_clip(x.float() * self.scale.float(), self.threshold).to(dtype)
        if not self.log_scaling:
            return x
        tau = 1.0 + self.alpha * torch.log(((positions + 1).float() / self.floor).clamp(min=1.0))
        return (x.float() * tau[:, None, None]).to(dtype)


def attention_residual(query: torch.Tensor, block_states: list[torch.Tensor], stream: torch.Tensor) -> torch.Tensor:
    """Each token's block states and its ``stream``, RMS-normed and mixed by one softmax per query: ``query``
    (queries, hidden) to (tokens, queries, hidden) in fp32."""
    states = unweighted_rms_norm(torch.stack([*block_states, stream], dim=1).float(), 1e-6)
    weights = torch.softmax((states @ query.float().T) * states.shape[-1] ** -0.5, dim=1)
    return torch.einsum("tbq,tbh->tqh", weights, states)


class MessageGate(nn.Module):
    """A pass's write-in of the previous pass's message: ``(1 - forget) * x + gain * message``, the two tanh gates
    read off both through a rank-``loop_gate_rank`` bottleneck."""

    def __init__(self, config: Inkling2Config):
        super().__init__()
        hidden, rank = config.hidden_size, config.loop_gate_rank
        self.eps = config.rms_norm_eps
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * hidden))
        self.forget_weight = nn.Parameter(torch.empty(hidden, rank))
        self.gain_weight = nn.Parameter(torch.empty(hidden, rank))

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        x, message = x.float(), message.float()
        both = torch.cat([unweighted_rms_norm(x, self.eps), unweighted_rms_norm(message, self.eps)], dim=-1)
        low = F.linear(both.to(self.down_weight.dtype), self.down_weight).float()
        forget = torch.tanh(F.linear(low, self.forget_weight.float()))
        gain = torch.tanh(F.linear(low, self.gain_weight.float()))
        return (1 - forget) * x + gain * message


class Controllers(nn.Module):
    """A loop layer's four message gates, as the checkpoint names them."""

    def __init__(self, config: Inkling2Config):
        super().__init__()
        self.attn = MessageGate(config)
        self.k = MessageGate(config)
        self.v = MessageGate(config)
        self.mlp = MessageGate(config)


class StaticShortConv(nn.Module):
    """A depthwise causal convolution over the last ``kernel`` tokens, added to its input."""

    def __init__(self, channels: int, kernel: int, name: str):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel))
        self.name = name
        self.out_scale = 1.0 / math.sqrt(kernel + 1)

    def forward(self, x: torch.Tensor, dynamic_input: torch.Tensor | None, state: LoopState, visit: int):
        dtype = x.dtype
        x = x.float()
        windows = state.history(self.name, visit, x)
        # conv1d's tap i reads the token kernel - 1 - i back
        taps = self.weight.float()[:, 0, :].flip(-1)
        return (((windows * taps).sum(-1) + x) * self.out_scale).to(dtype)


class DynamicShortConv(nn.Module):
    """A short causal convolution whose taps are static per channel plus per token and key/value head, projected from
    the projection's own input. On the global layers' keys and values."""

    def __init__(self, channels: int, hidden_size: int, heads: int, kernel: int, name: str):
        super().__init__()
        # tap index is the backward distance: static_w[0] weights the current token
        self.static_w = nn.Parameter(torch.zeros(kernel, channels))
        self.weight_proj = nn.Parameter(torch.empty(heads * kernel, hidden_size))
        self.heads, self.kernel, self.name = heads, kernel, name
        self.out_scale = 1.0 / math.sqrt(2 * kernel + 1)

    def forward(self, x: torch.Tensor, dynamic_input: torch.Tensor, state: LoopState, visit: int):
        dtype = x.dtype
        tokens, channels = x.shape
        dynamic = F.linear(dynamic_input, self.weight_proj).float().view(tokens, self.heads, 1, self.kernel)
        taps = self.static_w.float().T.view(self.heads, -1, self.kernel) + dynamic
        x = x.float()
        windows = state.history(self.name, visit, x).view(tokens, self.heads, -1, self.kernel)
        return (((windows * taps).sum(-1).reshape(tokens, channels) + x) * self.out_scale).to(dtype)


class Linear(nn.Module):
    """A bias-free projection whose parameter is ``<name>.weight``, as in the checkpoint."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class RelLogitsProj(nn.Module):
    def __init__(self, d_rel: int, extent: int):
        super().__init__()
        self.proj = nn.Parameter(torch.empty(d_rel, extent))


class Inkling2Attention(nn.Module):
    def __init__(self, config: Inkling2Config, sliding: bool):
        super().__init__()
        hidden, dim = config.hidden_size, config.head_dim
        self.heads, self.kv_heads, self.head_dim = config.num_attention_heads, config.num_key_value_heads, dim
        self.sliding = sliding
        self.window = config.sliding_window_size if sliding else None
        extent = config.sliding_window_size if sliding else config.rel_extent
        self.qk_threshold, self.eps = config.qk_l2_clip_threshold, config.rms_norm_eps
        self.scale = dim ** -0.5
        self.wq_du = Linear(hidden, self.heads * dim)
        self.wk_dv = Linear(hidden, config.kv_width)
        self.wv_dv = Linear(hidden, config.kv_width)
        self.wo_ud = Linear(self.heads * dim, hidden)
        self.wr_du = Linear(hidden, self.heads * config.d_rel)
        self.gate_attn = Linear(hidden, self.heads * dim)
        self.attn_sink_proj = Linear(hidden, self.heads)
        # only the global layers scale with the position
        self.q_l2_clip = ScaledL2Clip(config, self.heads, dim, config.qk_l2_clip_threshold, log_scaling=not sliding)
        self.rel_l2_clip = ScaledL2Clip(
            config, self.heads, config.d_rel, config.rel_l2_clip_threshold, log_scaling=not sliding,
        )
        self.rel_logits_proj = RelLogitsProj(config.d_rel, extent)
        kernel = config.sconv_kernel_size
        if sliding:
            self.k_sconv = StaticShortConv(config.kv_width, kernel, CONV_K)
            self.v_sconv = StaticShortConv(config.kv_width, kernel, CONV_V)
        else:
            self.k_sconv = DynamicShortConv(config.kv_width, hidden, self.kv_heads, kernel, CONV_K)
            self.v_sconv = DynamicShortConv(config.kv_width, hidden, self.kv_heads, kernel, CONV_V)

    def forward(
        self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, state: LoopState, visit: int,
    ) -> torch.Tensor:
        tokens = q_in.shape[0]
        positions = state.token_positions().to(q_in.device)
        q = self.q_l2_clip(self.wq_du(q_in).view(tokens, self.heads, self.head_dim), positions)
        k = self.k_sconv(self.wk_dv(k_in), k_in, state, visit).view(tokens, self.kv_heads, self.head_dim)
        v = self.v_sconv(self.wv_dv(v_in), v_in, state, visit).view(tokens, self.kv_heads, self.head_dim)
        k = l2_clip(k, self.qk_threshold)
        v = unweighted_rms_norm(v, self.eps)
        rel = self.rel_l2_clip(self.wr_du(q_in).view(tokens, self.heads, -1), positions)
        out = state.attend(
            visit, q, k, v, rel_logits=rel @ self.rel_logits_proj.proj, sinks=self.attn_sink_proj(q_in),
            window=self.window, scale=self.scale,
        ).reshape(tokens, -1)
        gate = torch.sigmoid(self.gate_attn(q_in).float())
        return self.wo_ud((out.float() * gate).to(out.dtype))


class Router(nn.Module):
    """The MoE gate: sigmoid scores in fp32, the bias steering the top-k choice only."""

    def __init__(self, config: Inkling2Config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size))
        self.bias = nn.Parameter(torch.zeros(config.n_routed_experts))
        self.top_k, self.route_scale = config.num_experts_per_tok, config.route_scale

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.sigmoid(F.linear(x.float(), self.weight.float()))
        index = torch.topk(scores + self.bias.float(), self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, index)
        return index, weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * self.route_scale


class Experts(nn.Module):
    """The experts' weights: ``w13_weight`` (experts, 2 * intermediate, hidden), gate and up rows interleaved as the
    checkpoint stores them, and ``w2_weight`` (experts, hidden, intermediate).

    Dense by default. `pack` instead keeps a checkpoint's NVFP4 or MXFP8 bytes and decodes the experts a step routes
    to as it runs them, which is what fits Small on one node: its experts are 587B of its 594B parameters.
    """

    def __init__(self, config: Inkling2Config, allocate: bool = True):
        super().__init__()
        experts, hidden, mid = config.n_routed_experts, config.hidden_size, config.intermediate_size
        # unallocated, the two wait empty for the loader, which then never holds a dense copy it is about to pack
        self.w13_weight = nn.Parameter(torch.empty(experts, 2 * mid, hidden) if allocate else torch.empty(0))
        self.w2_weight = nn.Parameter(torch.empty(experts, hidden, mid) if allocate else torch.empty(0))
        self.packed: dict[str, str] = {}

    def pack(self, name: str, kind: str, weight: torch.Tensor, scale: torch.Tensor, factor: torch.Tensor | None):
        """Hold ``name`` (``w13_weight`` or ``w2_weight``) quantized: ``kind`` nvfp4 or mxfp8, with the checkpoint's
        tensors as bytes and, for nvfp4, each expert's ``amax / outer_scale_denominator``."""
        if kind not in ("nvfp4", "mxfp8"):
            raise ValueError(f"unknown expert format {kind!r}")
        dtype, device = getattr(self, name).dtype, getattr(self, name).device
        delattr(self, name)
        self.register_buffer(f"{name}_bytes", weight.view(torch.uint8).to(device), persistent=False)
        self.register_buffer(f"{name}_scale", scale.view(torch.uint8).to(device), persistent=False)
        if kind == "nvfp4":
            self.register_buffer(f"{name}_factor", factor.float().to(device), persistent=False)
            if not hasattr(self, "e2m1_pairs"):
                self.register_buffer("e2m1_pairs", e2m1_pair_table().to(device), persistent=False)
        if not hasattr(self, "e4m3"):
            self.register_buffer("e4m3", e4m3_table().to(device), persistent=False)
        self.packed[name] = kind
        self.packed_dtype = dtype

    def weight(self, name: str, expert: torch.Tensor) -> torch.Tensor:
        kind = self.packed.get(name)
        if kind is None:
            return getattr(self, name)[expert]
        codes, scale = getattr(self, f"{name}_bytes")[expert], getattr(self, f"{name}_scale")[expert]
        if kind == "mxfp8":
            return dequantize_mxfp8(codes, scale, dtype=self.packed_dtype, e4m3=self.e4m3)
        return dequantize_nvfp4(
            codes, scale, getattr(self, f"{name}_factor")[expert], dtype=self.packed_dtype, pairs=self.e2m1_pairs,
            e4m3=self.e4m3,
        )


class Inkling2MoE(nn.Module):
    def __init__(self, config: Inkling2Config, allocate_experts: bool = True):
        super().__init__()
        self.gate = Router(config)
        self.experts = Experts(config, allocate_experts)
        self.gate_cap, self.up_cap = config.mlp_gate_softcap, config.mlp_up_softcap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        index, weights = self.gate(x)
        out = torch.zeros_like(x, dtype=torch.float32)
        for expert in index.unique():
            token, slot = torch.where(index == expert)
            gate_up = F.linear(x[token], self.experts.weight("w13_weight", expert))
            gate, up = gate_up[:, 0::2].float(), gate_up[:, 1::2].float()
            # the sigmoid sees the raw gate; the softcaps bound only the linear gate factor and up
            hidden = (softcap(gate, self.gate_cap) * torch.sigmoid(gate) * softcap(up, self.up_cap)).to(x.dtype)
            hidden = F.linear(hidden, self.experts.weight("w2_weight", expert)) * weights[token, slot, None]
            out.index_add_(0, token, hidden.float())
        return out.to(x.dtype)


class Inkling2Layer(nn.Module):
    def __init__(self, config: Inkling2Config, layer: int, allocate_experts: bool = True):
        super().__init__()
        hidden, eps, kernel = config.hidden_size, config.rms_norm_eps, config.sconv_kernel_size
        self.layer = layer
        self.sliding = config.is_sliding[layer]
        self.block_boundary = layer % config.n_layers_per_attn_res_block == 0
        self.attn = Inkling2Attention(config, self.sliding)
        self.mlp = Inkling2MoE(config, allocate_experts)
        if self.sliding:
            self.attn_norm = RMSNorm(hidden, eps)
        else:
            self.q_input_norm = RMSNorm(hidden, eps)
            self.k_input_norm = RMSNorm(hidden, eps)
            self.v_input_norm = RMSNorm(hidden, eps)
        self.mlp_norm = RMSNorm(hidden, eps)
        self.attn_sconv = StaticShortConv(hidden, kernel, CONV_ATTN)
        self.mlp_sconv = StaticShortConv(hidden, kernel, CONV_MLP)
        if config.looped and config.loop_start <= layer < config.loop_end:
            self.controllers = Controllers(config)

    def forward(
        self, x: torch.Tensor, block_states: list[torch.Tensor], attn_query: torch.Tensor | None,
        mlp_query: torch.Tensor, messages: torch.Tensor | None, state: LoopState, visit: int,
    ) -> torch.Tensor:
        """``x`` (tokens, hidden) through this layer on ``visit``. ``attn_query`` is None on layer 0, one query on a
        sliding layer and three (query, key, value) on a global one. ``messages`` (tokens, 4, hidden) are the previous
        pass's, for the query, key, value and MoE inputs. A block boundary appends ``x`` to ``block_states``."""
        dtype = x.dtype
        if attn_query is None:
            streams = (x,)
        else:
            streams = attention_residual(attn_query.view(-1, x.shape[-1]), block_states, x).unbind(1)
        if self.sliding:
            if messages is None:
                q_in = k_in = v_in = self.attn_norm(streams[0]).to(dtype)
            else:
                gates = (self.controllers.attn, self.controllers.k, self.controllers.v)
                q_in, k_in, v_in = (
                    self.attn_norm(gate(streams[0], messages[:, i])).to(dtype) for i, gate in enumerate(gates)
                )
        else:
            q_in, k_in, v_in = streams if len(streams) == 3 else streams * 3
            if messages is not None:
                q_in = self.controllers.attn(q_in, messages[:, 0])
                k_in = self.controllers.k(k_in, messages[:, 1])
                v_in = self.controllers.v(v_in, messages[:, 2])
            q_in = self.q_input_norm(q_in).to(dtype)
            k_in = self.k_input_norm(k_in).to(dtype)
            v_in = self.v_input_norm(v_in).to(dtype)
        attended = self.attn_sconv(self.attn(q_in, k_in, v_in, state, visit), None, state, visit).float()
        if self.block_boundary:
            # the stream restarts, and the block's input is read back through the attention residuals
            block_states.append(x)
            residual = attended
        else:
            residual = x.float() + attended
        mlp_in = attention_residual(mlp_query.view(1, -1), block_states, residual)[:, 0]
        if messages is not None:
            mlp_in = self.controllers.mlp(mlp_in, messages[:, 3])
        out = self.mlp_sconv(self.mlp(self.mlp_norm(mlp_in).to(dtype)), None, state, visit)
        return (residual + out).to(dtype)


class AttnRes(nn.Module):
    """The attention residuals' queries: ``attn_queries[i]`` is layer ``i + 1``'s (layer 0 reads its input as is)."""

    def __init__(self, config: Inkling2Config):
        super().__init__()
        hidden, sliding = config.hidden_size, config.is_sliding
        self.attn_queries = nn.ParameterList(
            torch.zeros(hidden) if sliding[layer] else torch.zeros(3, hidden)
            for layer in range(1, config.num_hidden_layers)
        )
        self.mlp_queries = nn.ParameterList(torch.zeros(hidden) for _ in range(config.num_hidden_layers))
        self.output_query = nn.Parameter(torch.zeros(hidden))


class Inkling2TextModel(nn.Module):
    """The checkpoint's ``model.llm``."""

    def __init__(self, config: Inkling2Config, allocate_experts: bool = True):
        super().__init__()
        hidden = config.hidden_size
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, hidden)
        self.embed_norm = RMSNorm(hidden, config.rms_norm_eps)
        self.layers = nn.ModuleList(
            Inkling2Layer(config, layer, allocate_experts) for layer in range(config.num_hidden_layers)
        )
        self.attn_res = AttnRes(config)
        self.norm = RMSNorm(hidden, config.rms_norm_eps)
        self.unembed = Linear(hidden, config.unpadded_vocab_size)
        if config.looped:
            # per loop layer: its query and MoE message queries, and its key and value ones
            self.middle_cycle_cross_pass_queries = nn.Parameter(torch.zeros(2 * config.loop_layers, hidden))
            self.middle_cycle_cross_pass_kv_queries = nn.Parameter(torch.zeros(2 * config.loop_layers, hidden))

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed(input_ids))

    def _message_query(self, loop_layer: int) -> torch.Tensor:
        """Loop layer ``loop_layer``'s four message queries, (4, hidden): query, key, value, MoE."""
        own = self.middle_cycle_cross_pass_queries[2 * loop_layer:2 * loop_layer + 2]
        kv = self.middle_cycle_cross_pass_kv_queries[2 * loop_layer:2 * loop_layer + 2]
        return torch.cat([own[:1], kv, own[1:]], dim=0)

    def _run(self, layer: int, x, block_states, messages, state: LoopState, loop_pass: int = 0) -> torch.Tensor:
        # a reference run may spread the layers over devices; everything a layer reads follows it to its own
        device = self.layers[layer].mlp_norm.weight.device
        if x.device != device:
            x = x.to(device)
            block_states[:] = [block.to(device) for block in block_states]
        attn_query = self.attn_res.attn_queries[layer - 1].to(device) if layer else None
        return self.layers[layer](
            x, block_states, attn_query, self.attn_res.mlp_queries[layer].to(device),
            None if messages is None else messages.to(device), state, self.config.visit(layer, loop_pass),
        )

    def forward(self, embeds: torch.Tensor, state: LoopState) -> torch.Tensor:
        config = self.config
        start, end = (config.loop_start, config.loop_end) if config.looped else (0, 0)
        x, block_states = embeds, []
        for layer in range(start):
            x = self._run(layer, x, block_states, None, state)
        before, blocks_before = x, list(block_states)
        for loop_pass in range(config.loop_passes if config.looped else 0):
            if loop_pass:
                # the previous pass's block states past its first, which is the loop's own input, and its output
                sources, last = block_states[len(blocks_before) + 1:], x
                x, block_states = before, list(blocks_before)
            for layer in range(start, end):
                messages = None
                if loop_pass:
                    at = last.device
                    messages = attention_residual(
                        self._message_query(layer - start).to(at), [source.to(at) for source in sources], last,
                    )
                x = self._run(layer, x, block_states, messages, state, loop_pass)
        for layer in range(end, config.num_hidden_layers):
            x = self._run(layer, x, block_states, None, state)
        out = attention_residual(self.attn_res.output_query.view(1, -1).to(x.device), block_states, x)[:, 0]
        return self.norm(out.to(self.norm.weight.device)).to(embeds.dtype)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return softcap(self.unembed(hidden).float(), self.config.final_logit_softcapping)


# The parameters the reference keeps in fp32 under a bf16 load: the routing, the static short convs, the residual and
# message queries, and the message gates' two output projections. Matched against the parameter's dotted name.
FP32_PARAMS = (
    ".mlp.gate.", ".attn_sconv.", ".mlp_sconv.", ".k_sconv.weight", ".v_sconv.weight", "attn_res.",
    "middle_cycle_cross_pass", ".forget_weight", ".gain_weight",
)


def keeps_fp32(name: str) -> bool:
    return any(part in f".{name}" for part in FP32_PARAMS) and not name.endswith("weight_proj")


class DenseState:
    """A `LoopState` that keeps every row's history itself, for a reference run: dense attention over each row's keys
    and plain tensors for the conv histories. A step lists its rows and how many tokens each brings, packed in that
    order; a row may sit a step out."""

    def __init__(self, config: Inkling2Config):
        self.config = config
        self.kernel = config.sconv_kernel_size
        self.rows: dict[int, dict] = {}
        self._step: list[tuple[int, int]] = []

    def begin_step(self, spans: dict[int, int]) -> None:
        """``spans``: each row's token count this step, in packing order."""
        self._step = list(spans.items())
        for row in spans:
            self.rows.setdefault(row, {"length": 0, "next": 0, "kv": {}, "conv": {}})
        for row, span in self._step:
            self.rows[row]["length"], self.rows[row]["next"] = self.rows[row]["next"], self.rows[row]["next"] + span

    def drop(self, row: int) -> None:
        self.rows.pop(row, None)

    def token_positions(self) -> torch.Tensor:
        return torch.cat([torch.arange(self.rows[row]["length"], self.rows[row]["next"]) for row, _ in self._step])

    def _split(self, x: torch.Tensor):
        offset = 0
        for row, span in self._step:
            yield self.rows[row], x[offset:offset + span]
            offset += span

    def history(self, name: str, visit: int, x: torch.Tensor) -> torch.Tensor:
        out = []
        for row, part in self._split(x):
            kept = row["conv"].get((name, visit))
            if kept is None:
                kept = part.new_zeros(self.kernel - 1, part.shape[1])
            full = torch.cat([kept.to(part.dtype), part], dim=0)
            row["conv"][name, visit] = full[full.shape[0] - (self.kernel - 1):].clone()
            out.append(full.unfold(0, self.kernel, 1).flip(-1))
        return torch.cat(out, dim=0)

    def attend(self, visit, q, k, v, *, rel_logits, sinks, window, scale) -> torch.Tensor:
        positions = self.token_positions().to(q.device)
        outs, offset = [], 0
        for row, span in self._step:
            sl = slice(offset, offset + span)
            offset += span
            outs.append(self._attend_row(
                self.rows[row], visit, q[sl], k[sl], v[sl], rel_logits[sl], sinks[sl], positions[sl], window, scale,
            ))
        return torch.cat(outs, dim=0)

    def _attend_row(self, row, visit, q, k, v, rel_logits, sinks, q_pos, window, scale) -> torch.Tensor:
        kept = row["kv"].get(visit)
        if kept is not None:
            k, v = torch.cat([kept[0], k], dim=0), torch.cat([kept[1], v], dim=0)
        end = int(q_pos[-1]) + 1
        k_pos = torch.arange(end - k.shape[0], end, device=q.device)
        if window is not None and k.shape[0] > window - 1:
            # the next query reaches window - 1 keys back
            row["kv"][visit] = (k[-(window - 1):], v[-(window - 1):])
        else:
            row["kv"][visit] = (k, v)
        tokens, heads, dim = q.shape
        kv_heads = k.shape[1]
        distance = q_pos[:, None] - k_pos[None, :]
        scores = torch.einsum("tkgd,nkd->kgtn", q.view(tokens, kv_heads, -1, dim), k) * scale
        scores = scores.reshape(heads, tokens, -1)
        extent = rel_logits.shape[-1]
        bias = rel_logits.transpose(0, 1).gather(-1, distance.clamp(0, extent - 1).expand(heads, -1, -1))
        scores = scores + bias.masked_fill((distance < 0) | (distance >= extent), 0.0)
        hidden = distance < 0 if window is None else (distance < 0) | (distance >= window)
        scores = scores.masked_fill(hidden, torch.finfo(scores.dtype).min)
        # the sink is one more logit per query, with a zero value: it only absorbs probability mass
        probs = torch.softmax(torch.cat([scores, sinks.T[..., None]], dim=-1).float(), dim=-1)[..., :-1].to(q.dtype)
        out = torch.einsum("kgtn,nkd->tkgd", probs.view(kv_heads, -1, tokens, k.shape[0]), v)
        return out.reshape(tokens, heads, dim)
