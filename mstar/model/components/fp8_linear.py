"""Linears that keep an fp8 checkpoint's weights (a config's ``dense_fp8``).

Each holds this rank's shard of an e4m3 weight, in a uint8 container so ``module.to(bf16)``
leaves it alone, and its ``weight_scale_inv`` blocks. The scales shard with the weight, so
every per-rank size must be a whole number of blocks. `dense_fp8_layers` picks a config's
pair from its checkpoint's format:

* block fp8 (`Fp8Linear`): one fp32 scale per ``block_size``. ``mstar.utils.dense_fp8`` runs
  it; ``reference`` dequantizes the weight per call (``kernels: reference``).
* MXFP8 (`Mxfp8Linear`): one UE8M0 byte per 32 values of a row. ``mstar::mxfp8_linear`` runs
  it on a GPU with cuBLASLt's block-scaled GEMM, a dequantized bf16 linear elsewhere.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import NamedTuple

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import divide
from mstar.model.components.block_scaled import MXFP8  # registers torch.ops.mstar.mxfp8_linear
from mstar.utils.fp8_block import (
    E8M0_DTYPE,
    FP8_DTYPE,
    Fp8BlockQuantConfig,
    Mxfp8QuantConfig,
    dequantize_fp8_block_weight,
    swizzle_block_scales,
)

REPLICATED, COLUMN, ROW = None, 0, 1


class DenseFp8Layers(NamedTuple):
    """The layers a config's dense linears run in when they stay fp8, less their widths, their
    ``comm_group`` and what they do under TP."""

    linear: Callable[..., Fp8Linear]
    gated_mlp: Callable[..., Fp8ParallelGatedMLP | Mxfp8ParallelGatedMLP]


def dense_fp8_layers(config) -> DenseFp8Layers | None:
    """The layers of ``config``'s checkpoint format (``quantization_config``) when its
    non-expert linears stay fp8 (``dense_fp8``), else None."""
    if not getattr(config, "dense_fp8", False):
        return None
    assert config.hidden_act == "silu", "the fp8 gate/up kernel applies SwiGLU"
    quant = config.quantization_config
    kwargs = {"reference": getattr(config, "kernels", "auto") == "reference"}
    if isinstance(quant, Mxfp8QuantConfig):
        return DenseFp8Layers(partial(Mxfp8Linear, **kwargs), partial(Mxfp8ParallelGatedMLP, **kwargs))
    if not isinstance(quant, Fp8BlockQuantConfig):
        raise ValueError(f"dense_fp8 needs an fp8 or mxfp8 checkpoint's quantization_config, got {quant!r}")
    kwargs["block_size"] = tuple(quant.weight_block_size)
    return DenseFp8Layers(partial(Fp8Linear, **kwargs), partial(Fp8ParallelGatedMLP, **kwargs))


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def reference(x, weight, scale, block_size, glu=False):
    """The numerics anchor: the weight dequantized as the loader would, then a plain linear
    in x.dtype."""
    w = dequantize_fp8_block_weight(weight, scale, block_size=block_size).to(x.dtype)
    y = torch.nn.functional.linear(x, w)
    return _swiglu(y) if glu else y


def _swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def fp8_block_linear(x, weight, scale, block_size, glu=False, use_reference=False):
    """``x @ (weight * scale).T`` (its SwiGLU with ``glu``): the dense_fp8 kernels on CUDA,
    ``reference`` with ``use_reference`` or on host tensors (tests, no triton needed)."""
    if use_reference or not x.is_cuda:
        return reference(x, weight, scale, block_size, glu)
    from mstar.utils import dense_fp8

    return dense_fp8.linear(x, weight, scale, block_size, glu)


class Fp8Linear(nn.Module):
    """``y = x @ (weight * weight_scale_inv).T`` over one rank's shard.

    ``shard``: REPLICATED, COLUMN (output rows) or ROW (input columns). ``merged`` > 1 stacks
    that many column shards (gate and up), each loaded by its shard id.
    """

    scale_dtype = torch.float32

    def __init__(
        self,
        in_features: int,
        out_features: int,
        block_size: tuple[int, int],
        comm_group: CommGroup | None = None,
        shard: int | None = REPLICATED,
        merged: int = 1,
        reduce_results: bool = False,
        reference: bool = False,
    ) -> None:
        super().__init__()
        comm_group = comm_group or CommGroup.trivial()
        self.reference = reference
        self.comm_group = comm_group
        self.tp_rank, self.tp_size = comm_group.rank, comm_group.world_size
        self.block_size = tuple(block_size)
        self.shard, self.merged = shard, merged
        self.reduce_results = reduce_results
        bo, bi = self.block_size
        tp = self.tp_size
        self.out_features = divide(out_features, tp) if shard == COLUMN else out_features
        self.in_features = divide(in_features, tp) if shard == ROW else in_features
        if shard == COLUMN and tp > 1:
            assert (self.out_features // merged) % bo == 0, (
                f"per-rank rows {self.out_features // merged} split a {bo}-row scale block")
        if shard == ROW and tp > 1:
            assert self.in_features % bi == 0, (
                f"per-rank columns {self.in_features} split a {bi}-column scale block")
        if merged > 1:
            assert (self.out_features // merged) % bo == 0
        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, dtype=torch.uint8),
            requires_grad=False)
        self.weight_scale_inv = nn.Parameter(
            torch.empty(_ceil_div(self.out_features, bo), _ceil_div(self.in_features, bi),
                        dtype=self.scale_dtype),
            requires_grad=False)
        self._attach_weight_loaders()

    def _attach_weight_loaders(self) -> None:
        bo, bi = self.block_size
        self.weight.weight_loader = partial(self._load, 1, 1)
        self.weight_scale_inv.weight_loader = partial(self._load, bo, bi)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._attach_weight_loaders()
        return result

    def _load(self, row_unit: int, col_unit: int, param: nn.Parameter,
              loaded: torch.Tensor, shard_id: int | None = None) -> None:
        """Copy this rank's slice of a full checkpoint tensor (fp8 weight or its scales)."""
        if param is self.weight:
            if loaded.dtype not in (FP8_DTYPE, torch.uint8):
                raise TypeError(
                    f"dense_fp8 expects an fp8 checkpoint weight, got {loaded.dtype}")
            loaded = loaded.view(torch.uint8)
        dst = param.data
        if self.merged > 1:
            assert shard_id is not None, "merged fp8 linear needs a shard id"
            rows = dst.shape[0] // self.merged
            dst = dst.narrow(0, int(shard_id) * rows, rows)
        else:
            assert shard_id is None
        if self.shard == COLUMN:
            rows = dst.shape[0]
            loaded = loaded.narrow(0, self.tp_rank * rows, rows)
        elif self.shard == ROW:
            cols = dst.shape[1]
            loaded = loaded.narrow(1, self.tp_rank * cols, cols)
        assert dst.shape == loaded.shape, (
            f"fp8 linear shard {tuple(loaded.shape)} does not fit {tuple(dst.shape)}")
        dst.copy_(loaded)

    def forward(self, x: torch.Tensor, glu: bool = False) -> torch.Tensor:
        y = fp8_block_linear(x, self.weight, self.weight_scale_inv, self.block_size, glu,
                             use_reference=self.reference)
        if self.reduce_results and self.tp_size > 1:
            y = self.comm_group.all_reduce(y)
        return y

    def process_weights_after_loading(self, device) -> None:
        if torch.device(device).type == "cuda":
            from mstar.utils import dense_fp8  # registers the op before any compile

            dense_fp8.reserve(device)

    def stack_rows(self, *linears: Fp8Linear) -> None:
        """Take the rows of ``linears``, loaded over the same input, as this linear's own. They are
        derived, so they are buffers no checkpoint or state dict names."""
        # each but the last ends on a scale block, so the next one's blocks start right after
        assert all(linear.out_features % self.block_size[0] == 0 for linear in linears[:-1])
        for name in ("weight", "weight_scale_inv"):
            shape, rows = getattr(self, name).shape, torch.cat([getattr(linear, name).data for linear in linears])
            assert rows.shape == shape, f"{name}: stacked {tuple(rows.shape)}, expected {tuple(shape)}"
            delattr(self, name)
            self.register_buffer(name, rows, persistent=False)

    def quantized_tensors(self) -> Mapping[str, torch.dtype]:
        return {"weight": torch.uint8, "weight_scale_inv": self.scale_dtype}

    def release(self) -> None:
        """Drop the storage (the absorbed MLA fuses its sources); keep the Parameters."""
        for p in (self.weight, self.weight_scale_inv):
            p.data = p.data.new_empty(0)


class Mxfp8Linear(Fp8Linear):
    """`Fp8Linear` over an MXFP8 checkpoint's weight: a UE8M0 ``weight_scale_inv`` byte ``e``
    scales 32 values of a row by ``2 ** (e - 127)``.

    ``process_weights_after_loading`` settles what runs: on a GPU with the block-scaled GEMM
    ``mstar::mxfp8_linear``, which quantizes ``x`` to MXFP8 as well, over the scales in the
    GEMM's layout (``weight_scale``); with ``reference`` or without that GEMM a bf16 linear
    over the dequantized weight. Until then the weight is dequantized per call.
    """

    scale_dtype = torch.uint8

    def __init__(
        self,
        in_features: int,
        out_features: int,
        comm_group: CommGroup | None = None,
        shard: int | None = REPLICATED,
        merged: int = 1,
        reduce_results: bool = False,
        reference: bool = False,
    ) -> None:
        super().__init__(
            in_features, out_features, Mxfp8QuantConfig.weight_block_size, comm_group, shard=shard, merged=merged,
            reduce_results=reduce_results, reference=reference)
        # the scales swizzled for the GEMM, in a uint8 container as the weight is
        self.register_buffer("weight_scale", None, persistent=False)

    def _load(self, row_unit: int, col_unit: int, param: nn.Parameter,
              loaded: torch.Tensor, shard_id: int | None = None) -> None:
        if param is self.weight_scale_inv:
            # a numeric copy into or out of another dtype would read the exponents as values
            if param.dtype != torch.uint8 or loaded.dtype not in (torch.uint8, E8M0_DTYPE):
                raise TypeError(f"mxfp8 scales are UE8M0 bytes; got {loaded.dtype} for a {param.dtype} parameter")
            loaded = loaded.view(torch.uint8)
        super()._load(row_unit, col_unit, param, loaded, shard_id)

    def forward(self, x: torch.Tensor, glu: bool = False) -> torch.Tensor:
        if self.weight_scale is not None:
            # the kernels index rows as ``row * K``
            rows = x.reshape(-1, self.in_features).contiguous()
            y = torch.ops.mstar.mxfp8_linear(
                rows, self.weight.view(FP8_DTYPE), self.weight_scale.view(E8M0_DTYPE))
            y = y.view(*x.shape[:-1], self.out_features)
        elif self.weight.dtype == torch.uint8:
            y = reference(x, self.weight, self.weight_scale_inv, self.block_size)
        else:
            y = torch.nn.functional.linear(x, self.weight.to(x.dtype))
        if glu:
            y = _swiglu(y)
        if self.reduce_results and self.tp_size > 1:
            y = self.comm_group.all_reduce(y)
        return y

    def process_weights_after_loading(self, device) -> None:
        del device  # the weight is on it
        scales = self.weight_scale_inv.data
        if not scales.numel():
            return  # settled already, or released
        if self.reference or MXFP8.unavailable_reason(self.weight.device) is not None:
            self.weight.data = dequantize_fp8_block_weight(self.weight.data, scales, self.block_size)
        else:
            MXFP8.check(self.out_features, self.in_features, torch.bfloat16)
            self.weight_scale = swizzle_block_scales(scales)
        self.weight_scale_inv.data = scales.new_empty(0)

    def quantized_tensors(self) -> Mapping[str, torch.dtype]:
        held = {"weight_scale_inv": torch.uint8}
        if self.weight_scale is not None:
            held["weight_scale"] = torch.uint8
        if self.weight_scale is not None or self.weight_scale_inv.numel():
            held["weight"] = torch.uint8  # else dequantized, or released
        return held


class _GatedMLP(nn.Module):
    """``ParallelGatedMLP`` over ``linear``'s fp8 weights: gate/up stacked column-parallel with
    SwiGLU in the same call, down row-parallel."""

    def __init__(
        self,
        linear: Callable[..., Fp8Linear],
        hidden_size: int,
        intermediate_size: int,
        comm_group: CommGroup | None,
        reduce_results: bool,
    ) -> None:
        super().__init__()
        self.gate_up_proj = linear(
            hidden_size, 2 * intermediate_size, comm_group=comm_group, shard=COLUMN, merged=2)
        self.down_proj = linear(
            intermediate_size, hidden_size, comm_group=comm_group, shard=ROW, reduce_results=reduce_results)
        self.intermediate_size_per_partition = self.gate_up_proj.out_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.gate_up_proj(x, glu=True))


class Fp8ParallelGatedMLP(_GatedMLP):
    """``ParallelGatedMLP`` over `Fp8Linear`s, the SwiGLU in the gate/up kernel's launch."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        block_size: tuple[int, int],
        comm_group: CommGroup | None = None,
        reduce_results: bool = True,
        reference: bool = False,
    ) -> None:
        super().__init__(
            partial(Fp8Linear, block_size=block_size, reference=reference), hidden_size, intermediate_size,
            comm_group, reduce_results)


class Mxfp8ParallelGatedMLP(_GatedMLP):
    """``ParallelGatedMLP`` over `Mxfp8Linear`s."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        comm_group: CommGroup | None = None,
        reduce_results: bool = True,
        reference: bool = False,
    ) -> None:
        super().__init__(
            partial(Mxfp8Linear, reference=reference), hidden_size, intermediate_size, comm_group, reduce_results)
