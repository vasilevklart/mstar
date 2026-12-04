"""The Inkling 2 checkpoints' expert formats: NVFP4 and MXFP8, as ``hf_quant_config.json`` (``quant_method``
``inkling2``) lays them out.

NVFP4 (``w*_weight`` uint8, with ``_scale``, ``_amax`` and ``_outer_scale_denominator``): two E2M1 codes per byte, the
even element in the low nibble, one float8 E4M3 scale per 16 values along the last axis, and one factor per expert,
``amax / outer_scale_denominator``.

MXFP8 (``w*_weight`` float8 E4M3, with ``_scale`` uint8): one power-of-two scale, ``2 ** (scale - 127)``, per 32
values along the last axis.

Both decode through byte lookup tables, so the same code runs on any device and reads the float8 tensors as bytes.
"""
from __future__ import annotations

import torch

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32


def e4m3_table() -> torch.Tensor:
    """The value of each float8 E4M3 (fn) byte, (256,) fp32: sign, 4 exponent bits at bias 7 and 3 mantissa bits, with
    no infinities. The two NaN bytes decode to NaN."""
    byte = torch.arange(256)
    sign = 1.0 - 2.0 * (byte >> 7).float()
    exponent, mantissa = (byte >> 3) & 0xF, (byte & 0x7).float()
    normal = (1.0 + mantissa / 8.0) * torch.exp2(exponent.float() - 7.0)
    subnormal = mantissa / 8.0 * 2.0 ** -6
    value = sign * torch.where(exponent == 0, subnormal, normal)
    value[(byte & 0x7F) == 0x7F] = float("nan")
    return value


def e2m1_pair_table() -> torch.Tensor:
    """The two E2M1 values a byte packs, (256, 2) fp32: the low nibble's first."""
    values = torch.tensor(E2M1_VALUES)
    byte = torch.arange(256)
    return torch.stack((values[byte & 0xF], values[byte >> 4]), dim=-1)


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.dtype == torch.uint8 else tensor.view(torch.uint8)


def dequantize_nvfp4(
    codes: torch.Tensor, scale: torch.Tensor, factor: torch.Tensor, *, dtype: torch.dtype,
    pairs: torch.Tensor | None = None, e4m3: torch.Tensor | None = None,
) -> torch.Tensor:
    """``codes`` (..., rows, cols / 2) uint8, ``scale`` (..., rows, cols / 16) E4M3 and ``factor`` (...) or a scalar,
    to (..., rows, cols) in ``dtype``."""
    pairs = e2m1_pair_table().to(codes.device) if pairs is None else pairs
    e4m3 = e4m3_table().to(codes.device) if e4m3 is None else e4m3
    block_scale = e4m3[_bytes(scale).long()]
    values = pairs[codes.long()].view(*block_scale.shape, NVFP4_BLOCK) * block_scale[..., None]
    values = values.view(*codes.shape[:-1], codes.shape[-1] * 2)
    factor = factor.float()
    if factor.dim():
        factor = factor.view(*factor.shape, *([1] * (values.dim() - factor.dim())))
    return (values * factor).to(dtype)


def dequantize_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype, e4m3: torch.Tensor | None = None,
) -> torch.Tensor:
    """``weight`` (..., rows, cols) E4M3 and ``scale`` (..., rows, cols / 32) uint8, to ``weight``'s shape in
    ``dtype``."""
    e4m3 = e4m3_table().to(weight.device) if e4m3 is None else e4m3
    values = e4m3[_bytes(weight).long()].view(*scale.shape, MXFP8_BLOCK)
    values = values * torch.exp2(scale.float() - 127.0)[..., None]
    return values.view(weight.shape).to(dtype)


def quantize_nvfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A test's inverse of `dequantize_nvfp4`, nearest value under a per-block amax scale: ``weight`` (experts, rows,
    cols) to its codes, E4M3 scales as bytes, per-expert amax and the denominator. Not the vendor's scale selection."""
    experts, rows, cols = weight.shape
    weight = weight.float()
    denominator = torch.tensor([448.0])
    amax = weight.abs().amax(dim=(1, 2)).clamp_min(1e-12)
    factor = (amax / denominator)[:, None, None, None]
    blocks = weight.view(experts, rows, cols // NVFP4_BLOCK, NVFP4_BLOCK)
    ideal = blocks.abs().amax(dim=-1, keepdim=True) / 6.0 / factor
    table = e4m3_table()
    table = torch.where(table.isnan() | (table < 0), torch.full_like(table, float("inf")), table)
    scale_byte = (ideal - table.view(1, 1, 1, 256)).abs().argmin(dim=-1)
    block_scale = table[scale_byte].clamp_min(1e-30)[..., None]
    values = torch.tensor(E2M1_VALUES)
    codes = ((blocks / (block_scale * factor))[..., None] - values).abs().argmin(dim=-1)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8).view(experts, rows, cols // 2)
    return packed, scale_byte.to(torch.uint8), amax, denominator
