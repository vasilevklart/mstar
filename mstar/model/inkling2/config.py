"""Inkling 2's text config, read off the HF ``config.json`` (``text_config``, with its ``loop_config`` when looped)."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

from mstar.model import keys

KV_CACHE = keys.KV_CACHE
SAMPLER = keys.SAMPLER
# one attention resource per mask over the one cache: the sliding layer visits and the global ones
ATTN_SLIDING = "attn_sliding"
ATTN_FULL = "attn_full"
# each layer visit's four short-conv histories, one Value per conv since their channel counts differ
CONV_K = "sconv_k"
CONV_V = "sconv_v"
CONV_ATTN = "sconv_attn"
CONV_MLP = "sconv_mlp"
CONV_STATES = (CONV_K, CONV_V, CONV_ATTN, CONV_MLP)

MODEL_TYPES = ("inkling2", "inkling2_loop")

# Would load fine and compute something else: the layers here are built for these values.
_PINNED = {
    "q_bias": False,
    "o_bias": False,
    "use_value_norm_no_gamma": True,
    "attn_res_normalize_values": True,
    "use_gate_bias": True,
    "n_shared_experts": 0,
}


@dataclass(frozen=True)
class Inkling2Config:
    vocab_size: int
    unpadded_vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    local_layer_ids: tuple[int, ...]
    sliding_window_size: int
    d_rel: int
    rel_extent: int
    log_scaling_n_floor: int
    log_scaling_alpha: float
    rms_norm_eps: float
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    sconv_kernel_size: int
    n_layers_per_attn_res_block: int
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    mlp_gate_softcap: float
    mlp_up_softcap: float
    route_scale: float
    final_logit_softcapping: float
    model_max_length: int
    # the loop: layers [loop_start, loop_end) run loop_passes times on shared weights; one pass is no loop
    loop_start: int = 0
    loop_end: int = 0
    loop_passes: int = 1
    loop_gate_rank: int = 0
    stop_token_ids: tuple[int, ...] = ()

    def __post_init__(self):
        block = self.n_layers_per_attn_res_block
        if self.loop_passes < 1:
            raise ValueError(f"loop_passes must be at least 1, got {self.loop_passes}")
        if self.loop_passes > 1:
            if not 0 < self.loop_start < self.loop_end <= self.num_hidden_layers:
                raise ValueError(f"loop layers [{self.loop_start}, {self.loop_end}) must lie inside the stack, after "
                                 f"layer 0")
            if self.loop_start % block or self.loop_end % block:
                raise ValueError(f"the loop [{self.loop_start}, {self.loop_end}) must start and end on a block of "
                                 f"{block} layers")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")

    @property
    def is_sliding(self) -> tuple[bool, ...]:
        local = set(self.local_layer_ids)
        return tuple(i in local for i in range(self.num_hidden_layers))

    @property
    def looped(self) -> bool:
        return self.loop_passes > 1

    @property
    def loop_layers(self) -> int:
        return self.loop_end - self.loop_start if self.looped else 0

    @property
    def num_visits(self) -> int:
        """Layer applications per token: every pass of a loop layer is its own visit, with its own state."""
        return self.num_hidden_layers + (self.loop_passes - 1) * self.loop_layers

    def visit(self, layer: int, loop_pass: int = 0) -> int:
        """The state id of ``layer`` on ``loop_pass``: the layer itself on the first pass, and ids past the stack for
        the later passes of a loop layer, pass by pass. The reference numbers its cache layers the same way."""
        if loop_pass == 0:
            return layer
        if not (self.looped and self.loop_start <= layer < self.loop_end and loop_pass < self.loop_passes):
            raise ValueError(f"layer {layer} has no pass {loop_pass}")
        return self.num_hidden_layers + (loop_pass - 1) * self.loop_layers + layer - self.loop_start

    def visit_layer(self, visit: int) -> int:
        """The layer whose weights ``visit`` runs."""
        if visit < self.num_hidden_layers:
            return visit
        return self.loop_start + (visit - self.num_hidden_layers) % self.loop_layers

    @property
    def sliding_visits(self) -> frozenset[int]:
        sliding = self.is_sliding
        return frozenset(v for v in range(self.num_visits) if sliding[self.visit_layer(v)])

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_dict(cls, data: dict) -> Inkling2Config:
        if data.get("model_type") not in MODEL_TYPES:
            raise ValueError(f"Inkling 2's model_type must be one of {MODEL_TYPES}; got {data.get('model_type')!r}")
        text = dict(data["text_config"])
        for name, supported in _PINNED.items():
            if text.get(name, supported) != supported:
                raise ValueError(f"Inkling 2's {name} must be {supported!r}; got {text.get(name)!r}")
        for name in ("swa_head_dim", "swa_num_attention_heads", "swa_num_key_value_heads"):
            if text.get(name, text[name[4:]]) != text[name[4:]]:
                raise ValueError(f"Inkling 2's sliding layers must share the global layers' {name[4:]}")
        loop = text.get("loop_config") or {}
        if loop.get("is_varloop"):
            raise ValueError("the variable-pass research checkpoint is not served; this one sets is_varloop")
        eos = data.get("eos_token_id", text.get("eos_token_id"))
        derived = {
            "local_layer_ids": tuple(text["local_layer_ids"]),
            "loop_start": loop.get("core_start", 0),
            "loop_end": loop.get("core_end", 0),
            "loop_passes": loop.get("num_passes", 1),
            "loop_gate_rank": loop.get("gate_rank", 0),
            "stop_token_ids": tuple(eos) if isinstance(eos, list) else (eos,),
        }
        return cls(**{f.name: derived.get(f.name, text.get(f.name)) for f in fields(cls)})

    @classmethod
    def from_hf(cls, path: str | Path) -> Inkling2Config:
        return cls.from_dict(json.loads((Path(path) / "config.json").read_text()))
