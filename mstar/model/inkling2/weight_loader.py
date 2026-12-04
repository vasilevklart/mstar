"""Loads a Thinking Machines Inkling 2 checkpoint's ``model.llm.*`` tensors into `Inkling2TextModel`, whose parameters
keep the checkpoint's names. What differs from a plain copy:

- the experts arrive as NVFP4 or MXFP8 (`mstar.model.inkling2.quant`) and are decoded to the node's dtype, or kept
  packed (``pack_experts``) and decoded as they run;
- the unembedding is padded to ``vocab_size`` rows and only its first ``unpadded_vocab_size`` are read;
- the reference's fp32 parameters stay fp32 (`keeps_fp32`).
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import torch

from mstar.model.inkling2.language_model import Inkling2TextModel, keeps_fp32
from mstar.model.inkling2.quant import dequantize_mxfp8, dequantize_nvfp4, e2m1_pair_table, e4m3_table

logger = logging.getLogger(__name__)

PREFIX = "model.llm."
_EXPERT_AUX = ("_scale", "_amax", "_outer_scale_denominator")
# experts decoded per chunk: the decode's fp32 intermediate is 4x the chunk's bf16 size
_CHUNK = 8


def checkpoint_shards(path: str | Path) -> dict[str, Path]:
    """Each ``model.llm.*`` tensor's shard, from ``model.safetensors.index.json``."""
    path = Path(path)
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    return {name: path / shard for name, shard in index.items() if name.startswith(PREFIX)}


def _decode_experts(tensors: dict[str, torch.Tensor], name: str, dtype: torch.dtype, device) -> torch.Tensor:
    weight, scale = tensors[name], tensors[f"{name}_scale"]
    amax = tensors.get(f"{name}_amax")
    experts, rows = weight.shape[:2]
    cols = weight.shape[2] * (2 if amax is not None else 1)
    out = torch.empty(experts, rows, cols, dtype=dtype, device=device)
    e4m3 = e4m3_table().to(device)
    pairs = e2m1_pair_table().to(device)
    factor = None if amax is None else (amax.float() / tensors[f"{name}_outer_scale_denominator"].float()).to(device)
    for start in range(0, experts, _CHUNK):
        chunk = slice(start, start + _CHUNK)
        codes, block = weight[chunk].to(device), scale[chunk].to(device)
        if amax is None:
            out[chunk] = dequantize_mxfp8(codes, block, dtype=dtype, e4m3=e4m3)
        else:
            out[chunk] = dequantize_nvfp4(codes, block, factor[chunk], dtype=dtype, pairs=pairs, e4m3=e4m3)
    return out


def load_text_weights(
    model: Inkling2TextModel, path: str | Path, *, dtype: torch.dtype, pack_experts: bool = False,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Fill ``model`` from the checkpoint at ``path``, each parameter on the device it already sits on, in ``dtype``
    or fp32. Raises on a tensor the model has no parameter for, and on a parameter the checkpoint leaves unset."""
    from safetensors import safe_open

    shards = checkpoint_shards(path)
    params = dict(model.named_parameters())
    unset = set(params)
    by_shard: dict[Path, list[str]] = {}
    for name, shard in shards.items():
        by_shard.setdefault(shard, []).append(name[len(PREFIX):])

    def assign(name: str, tensor: torch.Tensor) -> None:
        param = params[name]
        if tensor.shape != param.shape:
            raise ValueError(f"{name}: the checkpoint has {tuple(tensor.shape)} and the model {tuple(param.shape)}")
        want = torch.float32 if keeps_fp32(name) else dtype
        param.data = tensor.to(device=param.device, dtype=want)
        unset.discard(name)

    expert_parts: dict[str, dict[str, torch.Tensor]] = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(shard), framework="pt") as reader:
            for name in sorted(names):
                tensor = reader.get_tensor(PREFIX + name)
                if ".mlp.experts." in name:
                    base = name
                    for suffix in _EXPERT_AUX:
                        base = base.removesuffix(suffix)
                    parts = expert_parts.setdefault(base, {})
                    parts[name[name.index(".mlp.experts.") + len(".mlp.experts."):]] = tensor
                    continue
                if name == "unembed.weight":
                    tensor = tensor[:model.config.unpadded_vocab_size]
                if name not in params:
                    raise ValueError(f"the checkpoint's {PREFIX}{name} has no parameter in the model")
                assign(name, tensor)
        # a layer's expert tensors can straddle two shards, so they wait until all of one weight's parts are in
        for base in [b for b, parts in expert_parts.items() if _complete(b.rsplit(".", 1)[1], parts)]:
            parts = expert_parts.pop(base)
            module_name, weight_name = base.rsplit(".", 1)
            experts = model.get_submodule(module_name)
            device = getattr(experts, weight_name).device
            if weight_name not in parts or f"{weight_name}_scale" not in parts:
                # a dense checkpoint
                assign(base, parts[weight_name])
            elif pack_experts:
                kind = "nvfp4" if f"{weight_name}_amax" in parts else "mxfp8"
                factor = None
                if kind == "nvfp4":
                    factor = parts[f"{weight_name}_amax"].float() / parts[
                        f"{weight_name}_outer_scale_denominator"].float()
                experts.pack(weight_name, kind, parts[weight_name], parts[f"{weight_name}_scale"], factor)
                unset.discard(base)
            else:
                getattr(experts, weight_name).data = _decode_experts(parts, weight_name, dtype, device)
                unset.discard(base)
            if progress is not None:
                progress(base)
    if expert_parts:
        raise ValueError(f"incomplete expert tensors for {sorted(expert_parts)}")
    if unset:
        raise ValueError(f"the checkpoint sets no value for {sorted(unset)[:8]} ({len(unset)} parameters)")


def _complete(weight_name: str, parts: dict[str, torch.Tensor]) -> bool:
    """Whether every tensor of one expert weight has been read: the weight alone when dense, the weight and its scale
    for MXFP8 (a float8 weight), and all four for NVFP4 (a uint8 weight)."""
    weight = parts.get(weight_name)
    if weight is None:
        return False
    if weight.dtype == torch.uint8:
        return all(f"{weight_name}{suffix}" in parts for suffix in _EXPERT_AUX)
    if weight.dtype == torch.float8_e4m3fn:
        return f"{weight_name}_scale" in parts
    return True
