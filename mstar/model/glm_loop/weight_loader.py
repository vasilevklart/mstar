"""HF GLM-5.4 checkpoint loading: the checkpoint's names on the module tree, its quantized formats, the parameters that
stay fp32, and the keys and slices one TP rank reads.

The four trees the text node loads name every weight alike. Block FP8 and MXFP8 add a ``weight_scale_inv`` per fp8
``weight``: fp32 per 128 x 128 block, or a UE8M0 byte per 32 values of a row. ModelOpt's NVFP4 adds three tensors to a
routed expert's ``weight``, on every layer but the MTP one: ``weight_scale``, ``weight_scale_2`` and ``input_scale``.
The vision tower's keys (``VISION_PREFIX``) go to the ``vision_encoder`` node, and the MTP layer's (the layer after the
trunk's last) to ``mtp`` where the model drafts.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator

import torch
from torch import nn

from mstar.model.glm_loop.config import GlmLoopModelConfig, Nvfp4ExpertsQuantConfig
from mstar.model.loader.base import StackedParamRule
from mstar.utils.fp8_block import Fp8BlockQuantConfig, Mxfp8QuantConfig, dequant_fp8_block_stream

logger = logging.getLogger(__name__)

TEXT_PREFIX = "model.language_model."
VISION_PREFIX = "model.visual."

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
# loop cycle c's damp gate, at the checkpoint's top level
_LOOP_GATE_RE = re.compile(r"^loop_region_gate_1_(\d+)\.(weight|bias)$")
_EXPERT_RE = re.compile(r"(.*)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(\w+)$")

# The fp8 linears' names without ``.weight``. The routed experts stay fp8 under ``moe_fp8_resident`` and the dense ones
# under ``dense_fp8``. The rest dequantize: kv_b_proj, which the absorbed MLA folds into bf16, and the indexer's.
_ROUTED_EXPERT_RE = re.compile(r"\.experts\.\d+\.(gate_proj|up_proj|down_proj)$")
_DENSE_FP8_RE = re.compile(
    r"\.(self_attn\.(q_a_proj|kv_a_proj_with_mqa|q_b_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$")
_SHARED_EXPERT_RE = re.compile(r"\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)$")

# the MTP layer's keys that sit on the MTP module itself; the others are its decoder layer's
_MTP_GLUE = ("enorm.", "hnorm.", "eh_proj.", "shared_head.")

# Parameters that hold fp32 after ``model.to(bf16)``. The checkpoint stores the router's bias, FP8's block scales and
# NVFP4's per-tensor ones in fp32, and the indexer's key norm in bf16, which the reference widens because it computes
# that norm in fp32. MXFP8's scales are bytes, which a cast leaves alone.
_FP32_PARAM_RE = re.compile(r"(\.e_score_correction_bias|_scale_inv|_scale_2|\.indexer\.k_norm\.(weight|bias))$")


def _layer_of(name: str) -> int | None:
    m = _LAYER_RE.match(name)
    return None if m is None else int(m[1])


def _trunk_name(name: str, expert_format: str | None = None) -> str:
    """The module's name of a text tensor: the prefix, the shared expert's name, and an expert's index moved past its
    projection, where the stacking rules read it, with its layer's ``expert_format``."""
    if name.startswith(TEXT_PREFIX):
        name = "model." + name[len(TEXT_PREFIX):]
    name = name.replace(".shared_experts.", ".shared_expert.")
    m = _EXPERT_RE.match(name)
    return name if m is None else f"{m[1]}.experts.{m[3]}.__expert{m[2]}__.{expert_format}.{m[4]}"


def glm_loop_name_remapper(config: GlmLoopModelConfig) -> Callable[[str], str]:
    """Checkpoint name -> module name, before the stacking rules: a loop gate onto ``model.loop_damp_gates``, the layer
    after the trunk's last onto ``mtp``, and every other text tensor in place."""
    num_hidden_layers = config.num_hidden_layers

    def remap(name: str) -> str:
        if gate := _LOOP_GATE_RE.match(name):
            return f"model.loop_damp_gates.{gate[1]}.{gate[2]}"
        layer = _layer_of(name)
        if layer is None:
            return _trunk_name(name)
        if layer < num_hidden_layers:
            return _trunk_name(name, config.expert_format(layer))
        if layer > num_hidden_layers:
            # one draft module: a second next-token layer would overwrite the first
            raise ValueError(f"{name}: MTP serves one next-token layer, {num_hidden_layers}; the checkpoint has more")
        sub_key = name[_LAYER_RE.match(name).end():]
        return _trunk_name("mtp." + ("" if sub_key.startswith(_MTP_GLUE) else "transformer_layer.") + sub_key,
                           config.expert_format(layer))

    return remap


def glm_loop_stacked_params(config: GlmLoopModelConfig) -> list[StackedParamRule]:
    """The rules that fuse gate and up projections, and every expert, into one parameter each, for each format a layer's
    experts are in. A ``.weight`` rule would match a ``.weight_scale_inv`` key too, so the longest name comes first, and
    each rule names its whole target, since a strict load asks every rule whose target a parameter holds for its
    shard."""
    formats = sorted({config.expert_format(layer) for layer in config.latent_layer_ids} - {None})
    held = sorted(((f".{each}.{part.tensor}", suffix) for each in formats
                   for suffix, part in config.expert_parts(each).items()), key=lambda rule: -len(rule[0]))
    targets = (("gate", "gate_up_proj"), ("up", "gate_up_proj"), ("down", "down_proj"))
    experts = [
        StackedParamRule(f".experts.{target}{suffix}", f".experts.{kind}_proj.__expert{i}__{part}", f"{kind}:{i}")
        for i in range(config.n_routed_experts) for kind, target in targets for part, suffix in held
    ]
    return experts + [
        StackedParamRule(f".gate_up_proj{part}", f".{proj}{part}", shard)
        for part in (".weight_scale_inv", ".weight") for shard, proj in enumerate(("gate_proj", "up_proj"))
    ]


def restore_fp32_params(module: nn.Module) -> None:
    """Widen the parameters that stay fp32 (`_FP32_PARAM_RE`), before loading into them."""
    for name, param in module.named_parameters():
        if _FP32_PARAM_RE.search(name) and param.is_floating_point() and param.dtype != torch.float32:
            param.data = param.data.float()


def text_keys(checkpoint_keys: Iterable[str], num_hidden_layers: int, load_mtp: bool) -> list[str]:
    """The keys the text node reads: every one but the vision tower's, and the MTP layer's only with ``load_mtp``."""
    return [
        key for key in checkpoint_keys
        if not key.startswith(VISION_PREFIX)
        and (load_mtp or (layer := _layer_of(key)) is None or layer < num_hidden_layers)
    ]


def build_glm_loop_read_plan(
    checkpoint_keys: Iterable[str], config: GlmLoopModelConfig, tp_rank: int, tp_size: int, load_mtp: bool = False,
) -> tuple[set[str], dict[str, tuple[int, int, int]]]:
    """The keys this rank's text node reads, and for each quantized routed expert's tensor the ``(dim, start, stop)``
    slice of it that is this rank's: gate and up by rows, down by columns, in whole scale blocks. A scalar, and a bf16
    expert, is read whole."""
    keys = set(text_keys(checkpoint_keys, config.num_hidden_layers, load_mtp))
    inner = config.moe_intermediate_size // tp_size
    parts = {each: {part.tensor: part for part in config.expert_parts(each).values()}
             for each in {config.expert_format(layer) for layer in config.latent_layer_ids} - {None, "bf16"}}
    for each, held in parts.items():
        if any(span and inner % span for part in held.values() for span in part[1:]):
            raise ValueError(f"an expert's {inner} intermediate rows a rank (TP {tp_size}) split a scale block of its "
                             f"{each} checkpoint")
    specs = {}
    for key in keys:
        if (m := _EXPERT_RE.match(key)) is None:
            continue
        part = parts.get(config.expert_format(_layer_of(key)), {}).get(m[4])
        if part is None or part.rows is None:
            continue
        dim = 1 if m[3] == "down_proj" else 0
        size = inner // part[1 + dim]
        specs[key] = (dim, tp_rank * size, (tp_rank + 1) * size)
    return keys, specs


def load_glm_loop_hf_weights(
    module: nn.Module, weights: Iterable[tuple[str, torch.Tensor]], config: GlmLoopModelConfig,
) -> set[str]:
    """Load the text node's checkpoint stream into ``module``, a model built from ``config``, and return the parameters
    loaded, which is all of them.

    Raises on a tensor no parameter takes, on a parameter or an expert's part of one that gets no tensor, on an fp8
    weight without its scales, on fp8 tensors where the config declares none, and on an NVFP4 expert whose input scales
    aren't what the export writes."""
    from mstar.model.loader.base import load_weights_into

    quant = config.quantization_config
    weights = _text_weights(weights, config.num_hidden_layers, config.mtp_num_draft_tokens > 0)
    if isinstance(quant, Nvfp4ExpertsQuantConfig):
        weights = _checked_input_scales(weights, config)
    if not isinstance(quant, Fp8BlockQuantConfig | Mxfp8QuantConfig):
        weights = _refuse_fp8(weights, config)
    else:
        kept = [
            pattern for on, pattern in (
                (config.moe_fp8_resident, _ROUTED_EXPERT_RE), (config.dense_fp8, _DENSE_FP8_RE),
                (config.fp8_shared_expert, _SHARED_EXPERT_RE),
            ) if on
        ]
        weights = dequant_fp8_block_stream(
            weights, quant, keep_fp8=lambda base: any(pattern.search(base) for pattern in kept))
    restore_fp32_params(module)
    return load_weights_into(
        module, weights, stacked_params=glm_loop_stacked_params(config),
        name_remapper=glm_loop_name_remapper(config), strict=True,
    )


def _text_weights(
    weights: Iterable[tuple[str, torch.Tensor]], num_hidden_layers: int, load_mtp: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    """``weights`` without the tensors `text_keys` leaves out, dropped before any waits for its scales."""
    skipped = 0
    for name, tensor in weights:
        if text_keys((name,), num_hidden_layers, load_mtp):
            yield name, tensor
        else:
            skipped += 1
    if skipped:
        logger.info("GLM-5.4 load: skipped %d vision%s tensors.", skipped, "" if load_mtp else " and MTP")


def _refuse_fp8(
    weights: Iterable[tuple[str, torch.Tensor]], config: GlmLoopModelConfig,
) -> Iterator[tuple[str, torch.Tensor]]:
    """``weights``, refusing an fp8 weight, in its own dtype or as bytes, and a block scale: without an fp8 quantization
    config they would load unscaled. An NVFP4 expert's bytes go to a loader that checks them."""
    for name, tensor in weights:
        fp8 = name.endswith(".weight") and tensor.dtype.itemsize == 1
        if fp8 and tensor.dtype == torch.uint8 and _EXPERT_RE.match(name):
            fp8 = config.expert_format(_layer_of(name)) != "nvfp4"
        if fp8 or name.endswith("_scale_inv"):
            raise ValueError(f"{name} is fp8 or a block scale, and config.json declares no quantization_config for it")
        yield name, tensor


def _checked_input_scales(
    weights: Iterable[tuple[str, torch.Tensor]], config: GlmLoopModelConfig,
) -> Iterator[tuple[str, torch.Tensor]]:
    """``weights`` without the NVFP4 experts' ``input_scale``, each projection's activation range as ModelOpt calibrated
    it. The kernels scale each token by its own range instead, so nothing reads them, but a checkpoint that lacks one,
    or whose gate and up disagree on their one input, is not the export this loader was written for."""
    held: dict[tuple[int, int, str], torch.Tensor] = {}
    for name, tensor in weights:
        if not name.endswith(".input_scale"):
            yield name, tensor
            continue
        m, layer = _EXPERT_RE.match(name), _layer_of(name)
        if m is None or config.expert_format(layer) != "nvfp4" or tensor.numel() != 1:
            raise ValueError(f"{name} {tuple(tensor.shape)} is no NVFP4 expert's input scale")
        held[layer, int(m[2]), m[3]] = tensor.reshape(())
    layers = [layer for layer in config.latent_layer_ids if config.expert_format(layer) == "nvfp4"]
    want = [(layer, i, proj) for layer in layers for i in range(config.n_routed_experts)
            for proj in ("gate_proj", "up_proj", "down_proj")]
    if missing := [key for key in want if key not in held]:
        raise ValueError(f"{len(missing)} NVFP4 expert projections have no input_scale, e.g. {missing[:3]}")
    scales = torch.stack([held[key] for key in want]).view(-1, 3)
    if scales.is_meta:
        return
    gate, up, _ = scales.unbind(1)
    if not (scales.isfinite() & (scales > 0)).all() or not torch.equal(gate, up):
        raise ValueError("an NVFP4 expert's input_scale is not positive, or its gate's and up's differ")
