"""GLM-5.4 (glm_loop) architecture and generation config.

The text model is GLM-5.2's (MLA, DSA and the noaux_tc MoE, `Glm52ModelConfig`) with a looped region: the physical
layers run as a prelude, ``loop_cycles`` passes over one block of loop layers, and a coda. Every pass gates its update
(`loop_damp_gates`), and every pass after the first attends the first pass's latents through its picks together with a
sliding window of its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import torch

from mstar.model import keys
from mstar.model.glm52.components.indexer import is_full_indexer_layer
from mstar.model.glm52.config import Glm52ModelConfig
from mstar.utils.fp8_block import Fp8BlockQuantConfig, Mxfp8QuantConfig

# The declared state of the LLM node (`GlmLoopModel.declare_state`). KV holds the latents of every physical layer's
# first pass, INDEX_KEYS the DSA keys on its pages, and KV_LOOP_SWA the loop layers' latents of the second pass.
KV, ATTN = "kv", "attn"
INDEX_KEYS, TOPK = "index_keys", "index_topk"
KV_LOOP_SWA, LOOP_ATTN = "kv_loop_swa", "loop_swa_attn"
SAMPLER = keys.SAMPLER
# under MTP, what a verify step drafts from: the MTP layer's output at its anchor, and its first draft
MTP_SEED = "mtp_seed"
# with vision, the tower's keys and values within one step
VISION_TOKENS = keys.VISION_TOKENS
# the walk metadata that carries a request's prompt length, which `process_prompt` sets
PROMPT_LEN = "prompt_len"

_HF_REQUIRED_KEYS = (
    "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "rms_norm_eps", "hidden_act",
    "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
    "index_n_heads", "index_head_dim", "index_topk",
    "first_k_dense_replace", "intermediate_size", "moe_intermediate_size", "n_routed_experts", "n_shared_experts",
    "num_experts_per_tok", "routed_scaling_factor", "scoring_func", "topk_method", "norm_topk_prob",
    "max_position_embeddings", "pad_token_id",
    "loop_prelude_layers", "loop_layers", "loop_cycles", "loop_coda_layers", "loop_swa_window",
)
_HF_OPTIONAL_KEYS = (
    "tie_word_embeddings", "index_share_for_mtp_iteration", "indexer_rope_interleave", "moe_router_dtype",
    "rope_interleave", "num_nextn_predict_layers", "index_topk_freq", "index_skip_topk_offset",
)


# the expert formats `mstar.utils.block_scaled_moe` runs
BLOCK_SCALED = ("mxfp8", "nvfp4")


@dataclass(frozen=True)
class Nvfp4ExpertsQuantConfig:
    """The ``quantization_config`` of a ModelOpt checkpoint (``quant_method: modelopt_mixed``) whose routed experts are
    in NVFP4 on some layers, and everything else in bf16."""

    layers: frozenset[int]

    @classmethod
    def from_hf_config_dict(cls, quant: dict | None, num_experts: int) -> Nvfp4ExpertsQuantConfig | None:
        """None for a config of another method; raises for a ModelOpt one that quantizes anything but whole layers of
        ``num_experts`` experts."""
        if not quant or quant.get("quant_method") != "modelopt_mixed":
            return None
        if quant.get("kv_cache_quant_algo"):
            raise ValueError(f"the checkpoint's kv_cache_quant_algo {quant['kv_cache_quant_algo']!r} is not served")
        name = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)")
        parts: dict[int, set[tuple[str, str]]] = {}
        for key, how in (quant.get("quantized_layers") or {}).items():
            m = name.fullmatch(key)
            if m is None or how.get("quant_algo") != "NVFP4" or how.get("group_size", 16) != 16:
                raise ValueError(f"the checkpoint quantizes {key} as {how}; GLM-5.4 serves ModelOpt's NVFP4 on routed "
                                 "experts alone, in groups of 16")
            parts.setdefault(int(m[1]), set()).add((m[2], m[3]))
        if not parts:
            raise ValueError("a modelopt_mixed quantization_config with no quantized_layers")
        whole = {(str(i), proj) for i in range(num_experts) for proj in ("gate_proj", "up_proj", "down_proj")}
        partial = sorted(layer for layer, held in parts.items() if held != whole)
        if partial:
            raise ValueError(f"the checkpoint's NVFP4 experts on layers {partial} are not every projection of experts "
                             f"0 to {num_experts - 1}")
        return cls(layers=frozenset(parts))


def quantization_from_hf(
    hf_config: Mapping, num_experts: int,
) -> Fp8BlockQuantConfig | Mxfp8QuantConfig | Nvfp4ExpertsQuantConfig | None:
    """A checkpoint's config.json's quantization, in the formats GLM-5.4 serves, for a model of ``num_experts`` routed
    experts. None where it declares none, or one the loader refuses by name."""
    quant = hf_config.get("quantization_config") or (hf_config.get("text_config") or {}).get("quantization_config")
    for kind in (Fp8BlockQuantConfig, Mxfp8QuantConfig):
        if (config := kind.from_hf_config_dict(quant)) is not None:
            return config
    return Nvfp4ExpertsQuantConfig.from_hf_config_dict(quant, num_experts)


class ExpertPart(NamedTuple):
    """One tensor of a routed expert's projection in the checkpoint, ``tensor`` its name's last part, and the weight's
    rows and columns each of its own spans: None for a scalar."""

    tensor: str
    rows: int | None
    cols: int | None


class LoopStep(NamedTuple):
    """One step of the layer schedule: physical layer ``layer`` on pass ``cycle`` of the loop (0 outside it)."""

    layer: int
    cycle: int


@dataclass
class GlmLoopModelConfig(Glm52ModelConfig):
    # --- the loop, over physical layers ---
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    # sequence positions each query of a later pass sees of that pass's own latents, its own included
    loop_swa_window: int = 128

    # --- interleaved 3D mRoPE: frequency pairs of the T, H and W axes ---
    mrope_section: tuple[int, int, int] = (8, 12, 12)

    # A query past index_topk attends its picks and a long prompt prefills in chunks, at every length: the second pass
    # reads the first one's latents through the first one's picks, so no other path is built.
    dsa_long_context: bool = True
    quantization_config: Fp8BlockQuantConfig | Mxfp8QuantConfig | Nvfp4ExpertsQuantConfig | None = None
    # Run an fp8 checkpoint's dense linears from bf16 copies of their weights. The model sets it for a GPU whose bf16
    # GEMMs are the faster ones at a decode step's rows (`GlmLoopModel._create_submodule`).
    dense_bf16: bool = False
    # the dtype the node computes and keeps its latents in; the reduced CPU tests take fp32
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self):
        super().__post_init__()
        if not (self.mla_absorb and self.dsa_long_context):
            raise ValueError("GLM-5.4 serves the absorbed MLA with its DSA only")
        if self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers != self.num_hidden_layers:
            raise ValueError(
                f"loop_prelude_layers {self.loop_prelude_layers}, loop_layers {self.loop_layers} and loop_coda_layers "
                f"{self.loop_coda_layers} must add up to num_hidden_layers {self.num_hidden_layers}")
        if min(self.loop_prelude_layers, self.loop_layers, self.loop_coda_layers) < 1:
            raise ValueError("the loop needs a layer before it, in it and after it")
        if self.loop_cycles != 2:
            # each later pass would keep a window pool of its own
            raise ValueError(f"loop_cycles must be 2, the passes GLM-5.4 runs, got {self.loop_cycles}")
        if 2 * sum(self.mrope_section) != self.qk_rope_head_dim or min(self.mrope_section) < 1:
            raise ValueError(f"mrope_section {self.mrope_section} must hold three positive counts adding up to half of "
                             f"qk_rope_head_dim {self.qk_rope_head_dim}")
        if self.index_head_dim < self.qk_rope_head_dim or self.index_head_dim & (self.index_head_dim - 1):
            raise ValueError(f"index_head_dim {self.index_head_dim} must be a power of two covering qk_rope_head_dim "
                             f"{self.qk_rope_head_dim}")
        if not is_full_indexer_layer(self, 0):
            raise ValueError("layer 0 must run an indexer: a layer without one takes the pick of the layer before it")

    @property
    def loop_layer_ids(self) -> range:
        """The physical layers every pass of the loop runs."""
        return range(self.loop_prelude_layers, self.loop_prelude_layers + self.loop_layers)

    @property
    def schedule(self) -> Iterator[LoopStep]:
        """The effective layers in order: the prelude, the loop once a cycle, the coda."""
        loop = self.loop_layer_ids
        yield from (LoopStep(layer, 0) for layer in range(loop.start))
        yield from (LoopStep(layer, cycle) for cycle in range(self.loop_cycles) for layer in loop)
        yield from (LoopStep(layer, 0) for layer in range(loop.stop, self.num_hidden_layers))

    @property
    def latent_layer_ids(self) -> range:
        """The physical layers, and after them the MTP layer where it is built."""
        return range(self.num_hidden_layers + (1 if self.mtp_num_draft_tokens else 0))

    @property
    def index_layer_ids(self) -> frozenset[int]:
        """Those of `latent_layer_ids` with an indexer."""
        return frozenset(i for i in self.latent_layer_ids if is_full_indexer_layer(self, i))

    @property
    def dense_fp8(self) -> bool:
        """Whether the dense linears stay in the checkpoint's fp8 format. Its NVFP4 one stores them in bf16."""
        return not self.dense_bf16 and isinstance(self.quantization_config, Fp8BlockQuantConfig | Mxfp8QuantConfig)

    @property
    def fp8_shared_expert(self) -> bool:
        # block fp8's decode kernels run it faster from bf16, as one chain with the routed experts
        return self.dense_fp8 and (isinstance(self.quantization_config, Mxfp8QuantConfig) or not self.tuned_kernels)

    def expert_format(self, layer_idx: int) -> str | None:
        """How layer ``layer_idx`` holds its routed experts: ``fp8`` (128 x 128 scale blocks), ``mxfp8``, ``nvfp4`` or
        ``bf16``; None for a dense layer."""
        quant = self.quantization_config
        if layer_idx < self.first_k_dense_replace:
            return None
        if isinstance(quant, Nvfp4ExpertsQuantConfig):
            return "nvfp4" if layer_idx in quant.layers else "bf16"
        if quant is None or not self.moe_fp8_resident:
            return "bf16"
        return "mxfp8" if isinstance(quant, Mxfp8QuantConfig) else "fp8"

    def expert_parts(self, weight_format: str) -> dict[str, ExpertPart]:
        """The parameters that hold a MoE block's experts in ``weight_format``, by the suffix each adds to
        ``gate_up_proj`` and ``down_proj``."""
        if weight_format == "bf16":
            return {"": ExpertPart("weight", 1, 1)}
        if weight_format == "nvfp4":
            return {"_packed": ExpertPart("weight", 1, 2), "_scale": ExpertPart("weight_scale", 1, 16),
                    "_scale_2": ExpertPart("weight_scale_2", None, None)}
        scale = ExpertPart("weight_scale_inv", *self.quantization_config.weight_block_size)
        if weight_format == "mxfp8":
            return {"_packed": ExpertPart("weight", 1, 1), "_scale": scale}
        return {"_fp8": ExpertPart("weight", 1, 1), "_scale_inv": scale}

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return self.eos_token_ids

    @classmethod
    def from_hf_config(cls, hf_config: dict) -> GlmLoopModelConfig:
        """Geometry from the checkpoint's config.json, a ``glm_loop`` config or its ``text_config``; serving knobs
        keep their defaults."""
        text = hf_config.get("text_config", hf_config)
        model_type = text.get("model_type")
        if model_type not in (None, "glm_loop_text"):
            raise ValueError(f"not a GLM-5.4 text config: model_type={model_type!r}")
        rope = text.get("rope_parameters") or {}
        missing = [k for k in _HF_REQUIRED_KEYS if k not in text]
        missing += [f"rope_parameters.{k}" for k in ("rope_theta", "mrope_section") if k not in rope]
        eos = hf_config.get("eos_token_id", text.get("eos_token_id"))
        if eos is None:
            missing.append("eos_token_id")
        if missing:
            raise ValueError(f"config.json lacks {missing}")
        # what the forward takes for granted
        fixed = {
            "n_group": (text.get("n_group", 1), 1), "topk_group": (text.get("topk_group", 1), 1),
            "scoring_func": (text["scoring_func"], "sigmoid"), "topk_method": (text["topk_method"], "noaux_tc"),
            "attention_bias": (text.get("attention_bias", False), False),
            "moe_router_dtype": (text.get("moe_router_dtype", "float32"), "float32"),
            "rope_type": (rope.get("rope_type", "default"), "default"),
            "partial_rotary_factor": (float(rope.get("partial_rotary_factor", 1.0)), 1.0),
            "rope_interleave": (text.get("rope_interleave", True), True),
            "indexer_rope_interleave": (text.get("indexer_rope_interleave", True), True),
            "tie_word_embeddings": (text.get("tie_word_embeddings", False), False),
        }
        differ = {key: got for key, (got, want) in fixed.items() if got != want}
        if differ:
            raise ValueError(f"config.json sets {differ}, which GLM-5.4's forward doesn't serve")
        config = cls(
            **{k: text[k] for k in (*_HF_REQUIRED_KEYS, *_HF_OPTIONAL_KEYS) if k in text},
            rope_theta=float(rope["rope_theta"]),
            mrope_section=tuple(int(n) for n in rope["mrope_section"]),
            eos_token_ids=tuple(eos) if isinstance(eos, (list, tuple)) else (eos,),
            quantization_config=quantization_from_hf(hf_config, text["n_routed_experts"]),
        )
        n = config.num_hidden_layers
        schedules = {
            "indexer_types": ["full" if is_full_indexer_layer(config, i) else "shared" for i in range(n)],
            "mlp_layer_types": ["dense" if i < config.first_k_dense_replace else "sparse" for i in range(n)],
        }
        for key, want in schedules.items():
            if text.get(key) is not None and list(text[key]) != want:
                raise ValueError(f"config.json {key} disagrees with the schedule this model derives: got "
                                 f"{text[key]}, want {want}")
        return config

    @classmethod
    def reduced(cls, **overrides) -> GlmLoopModelConfig:
        """Tiny dims for CPU tests with random weights, in fp32. The loop opens on a layer that shares the prelude's
        pick and holds one indexer, the coda shares the loop's, and an MTP layer would run its own."""
        return cls(**{**dict(
            dtype=torch.float32,
            vocab_size=256, hidden_size=128, num_hidden_layers=9, num_attention_heads=4,
            loop_prelude_layers=3, loop_layers=4, loop_coda_layers=2, loop_swa_window=16,
            q_lora_rank=48, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16,
            mrope_section=(2, 3, 3), rope_theta=10000.0,
            # 16 heads, the fewest the paged DSA's score kernels take on CUDA; layers 0, 1, 5 and 9 run an indexer
            index_n_heads=16, index_head_dim=32, index_topk=64, index_topk_freq=4, index_skip_topk_offset=2,
            first_k_dense_replace=1, intermediate_size=256, moe_intermediate_size=64, n_routed_experts=4,
            n_shared_experts=1, num_experts_per_tok=2,
            max_position_embeddings=4096, max_seq_len=512,
            eos_token_ids=(250, 251, 252), pad_token_id=250, prefill_capture_batch_sizes=[1],
        ), **overrides})

    @classmethod
    def reduced_quantized(cls, weight_format: str, **overrides) -> GlmLoopModelConfig:
        """`reduced` over an MXFP8 checkpoint, or one whose trunk's experts are NVFP4 and the MTP layer's bf16."""
        config = cls.reduced(**overrides)
        config.quantization_config = Mxfp8QuantConfig() if weight_format == "mxfp8" else Nvfp4ExpertsQuantConfig(
            frozenset(range(config.first_k_dense_replace, config.num_hidden_layers)))
        return config

    @classmethod
    def reduced_fp8(cls, block: tuple[int, int] = (16, 16), **overrides) -> GlmLoopModelConfig:
        return cls.reduced(quantization_config=Fp8BlockQuantConfig(weight_block_size=block), **overrides)


@dataclass
class GlmLoopVisionConfig:
    """The ViT and its projector (config.json ``vision_config``), and the ids that place its tokens in a prompt: a run
    of ``<|image|>`` pads per image and per two-frame group of a video, a pad per ``spatial_merge_size ** 2``
    patches."""

    depth: int = 24
    hidden_size: int = 1024
    num_heads: int = 16
    intermediate_size: int = 4096
    hidden_act: str = "silu"
    in_channels: int = 3
    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    # the LLM's width
    out_hidden_size: int = 6144
    projection_intermediate_size: int = 10240
    rms_norm_eps: float = 1e-5
    # the SwiGLUs' clamp, which GLM-5.4's tower has none of
    swiglu_limit: float | None = None
    # axial 2D rope over the patch grid
    rope_theta: float = 10000.0
    image_token_id: int = 154854
    video_token_id: int = 154855
    image_start_token_id: int = 154830
    image_end_token_id: int = 154831
    video_start_token_id: int = 154832
    video_end_token_id: int = 154833

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_hf_config(cls, hf_config: dict) -> GlmLoopVisionConfig | None:
        """The checkpoint's tower, or None for a config.json without one."""
        vision = hf_config.get("vision_config")
        if vision is None:
            return None
        rope = vision.get("rope_parameters") or {}
        if rope.get("rope_type", "axial") != "axial":
            raise ValueError(f"GLM-5.4's ViT takes axial rope only; config.json names {rope['rope_type']!r}")
        if vision.get("hidden_act", "silu") != "silu" or not vision.get("attention_bias", True):
            raise ValueError("GLM-5.4's ViT is a SwiGLU tower with biased attention; config.json differs")
        # a key config.json leaves out takes this class's default, transformers' GlmLoopVisionConfig's
        given = {
            name: kind(vision[name]) for name, kind in (
                ("depth", int), ("hidden_size", int), ("num_heads", int), ("intermediate_size", int),
                ("in_channels", int), ("patch_size", int), ("temporal_patch_size", int), ("spatial_merge_size", int),
                ("out_hidden_size", int), ("projection_intermediate_size", int), ("rms_norm_eps", float),
            ) if vision.get(name) is not None
        }
        ids = {
            name: int(hf_config[name]) for name in (
                "image_token_id", "video_token_id", "image_start_token_id", "image_end_token_id",
                "video_start_token_id", "video_end_token_id",
            ) if hf_config.get(name) is not None
        }
        limit = vision.get("swiglu_limit")
        theta = rope.get("rope_theta", vision.get("rope_theta"))
        return cls(
            **given, **ids, swiglu_limit=float(limit) if limit and limit > 0 else None,
            **({} if theta is None else {"rope_theta": float(theta)}),
        )

    @classmethod
    def reduced(cls, out_hidden_size: int = 128) -> GlmLoopVisionConfig:
        """Tiny dims for CPU tests, ``out_hidden_size`` the reduced LLM's width."""
        return cls(
            depth=2, hidden_size=64, num_heads=4, intermediate_size=96, out_hidden_size=out_hidden_size,
            projection_intermediate_size=160,
            # in the reduced LLM's 256-token vocab, clear of its stop ids
            image_token_id=240, video_token_id=245, image_start_token_id=241, image_end_token_id=242,
            video_start_token_id=243, video_end_token_id=244,
        )
