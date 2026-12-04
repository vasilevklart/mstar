"""What Inkling 2's ``LLM`` node keeps between steps, as the state contract declares it.

A looped checkpoint declares one layer id per *visit* (`Inkling2Config.visit`): a pass of a loop layer writes its own
keys, values and conv inputs, so it is a layer of its own to the engine, on the weights of the layer it revisits.
Mini is 24 layers of weights and 48 layers of state. The passes themselves are a Python loop inside one forward; the
graph sees one node step per token, as for any decoder.

- ``kv_cache``: every visit appends one entry per token. The sliding visits read a window, which lets the pool free
  their pages past it, and the global ones read causally.
- four Values, one per short conv: the conv's last ``kernel - 1`` inputs per visit, in fp32 as the reference keeps
  them.

The declaration is what the engine can size, admit and place today. Two things the forward needs are past what its
kernels run, and `Inkling2TextModel` reaches them through `LoopState` until they do: the attention's per-query sink
and distance bias (``Attend`` takes neither on a paged read), and a conv on a Value without a linear attention.
"""
from __future__ import annotations

import torch

from mstar.engine.state import (
    Array,
    Attend,
    Causal,
    Entry,
    KVEntry,
    Positions,
    Read,
    Sampler,
    TensorType,
    Value,
    Window,
)
from mstar.model.inkling2.config import (
    ATTN_FULL,
    ATTN_SLIDING,
    CONV_ATTN,
    CONV_K,
    CONV_MLP,
    CONV_V,
    KV_CACHE,
    SAMPLER,
    Inkling2Config,
)

NODE = "LLM"


def declared_state(config: Inkling2Config, *, min_p: bool = False) -> list[Array | Sampler]:
    visits = frozenset(range(config.num_visits))
    sliding = config.sliding_visits
    attend = Attend(q_heads=config.num_attention_heads)
    taps = config.sconv_kernel_size - 1

    def conv(name: str, channels: int) -> Array:
        return Value(
            name, nodes={NODE}, layers=visits,
            entry=Entry({"conv": TensorType((channels, taps), dtype=torch.float32)}),
        )

    return [
        Array(
            KV_CACHE, nodes={NODE}, layers=visits,
            entry=KVEntry(heads=config.num_key_value_heads, head_dim=config.head_dim),
            # the checkpoint has no rotary embedding: positions only count, for the bias and the log scaling
            max_len=config.model_max_length, positions=Positions(),
            reads={
                ATTN_SLIDING: Read(mask=Window(config.sliding_window_size), op=attend, layers=sliding),
                ATTN_FULL: Read(mask=Causal(), op=attend, layers=visits - sliding),
            },
        ),
        conv(CONV_K, config.kv_width),
        conv(CONV_V, config.kv_width),
        conv(CONV_ATTN, config.hidden_size),
        conv(CONV_MLP, config.hidden_size),
        Sampler(SAMPLER, nodes={NODE}, vocab_size=config.unpadded_vocab_size, penalty=True, min_p=min_p),
    ]
