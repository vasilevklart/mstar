"""Block FP8 quantized at load (``fp8_block``) without a GPU. The oracle is the format's own rounding: e4m3 keeps
three mantissa bits, so once a block's scale is divided out every element lands within half a step of the e4m3
values around it. The one test against the dequantized reference checks wiring only, since on host tensors that
reference is the op."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mstar.model.components.fp8_formats import FP8_BLOCK
from mstar.model.components.quant_linear import QuantLinear
from mstar.platforms import CudaPlatform, RocmPlatform
from mstar.utils import dense_fp8
from mstar.utils.fp8_block import (
    E8M0_DTYPE,
    FP8_DTYPE,
    Fp8BlockQuantConfig,
    Mxfp8QuantConfig,
    dequant_fp8_block_stream,
    dequantize_fp8_block_weight,
    quantize_fp8_block_weight,
)


def _weight(rows=256, cols=384, seed=0):
    g = torch.Generator().manual_seed(seed)
    # columns spanning six decades, so each block holds values far below its largest, some of them below e4m3's
    # smallest normal once scaled; the last block is all zeros
    w = torch.randn(rows, cols, generator=g) * torch.logspace(-5, 1, cols)
    w[128:, 256:] = 0
    return w.to(torch.bfloat16)


def _per_element(scale_inv, rows, cols):
    return scale_inv.repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :cols]


@pytest.mark.parametrize(("rows", "cols"), [(256, 384), (200, 300)], ids=["whole_blocks", "padded"])
def test_each_element_rounds_by_at_most_half_an_e4m3_step_of_its_own_binade(rows, cols):
    w = _weight(rows, cols)
    q, scale_inv = quantize_fp8_block_weight(w)
    assert q.dtype == FP8_DTYPE and scale_inv.dtype == torch.float32 and scale_inv.shape == (2, 3)
    scale = _per_element(scale_inv, *w.shape)
    u = w.float() / scale
    # below 2^-6 e4m3 is subnormal, with steps of 2^-9; above, a binade [2^e, 2^(e+1)) has steps of 2^(e-3)
    step = torch.where(u.abs() < 2**-6, torch.full_like(u, 2**-9), 2.0 ** (torch.floor(torch.log2(u.abs())) - 3))
    error = (dequantize_fp8_block_weight(q, scale_inv, out_dtype=torch.float32) - w.float()).abs() / scale
    assert (u.abs() < 2**-6).any(), "the weight reaches e4m3's subnormals"
    assert (error <= step / 2 * (1 + 2**-10)).all(), "an element rounded past the nearest e4m3 value"


def test_a_blocks_largest_value_takes_e4m3s_top_and_a_zero_block_stays_zero():
    q, scale_inv = quantize_fp8_block_weight(_weight())
    top = q.float().abs().view(2, 128, 3, 128).amax(dim=(1, 3))
    assert top[1, 2] == 0 and torch.equal(q[128:, 256:].float(), torch.zeros(128, 128))
    assert torch.isfinite(scale_inv).all() and scale_inv[1, 2] > 0
    top[1, 2] = 448
    assert torch.equal(top, torch.full_like(top, 448.0)), "a block that doesn't reach 448 wastes e4m3's range"


@pytest.mark.parametrize(("n", "k", "dtype", "match"), [
    (3072, 3000, torch.bfloat16, "K a multiple of 128"),
    (3000, 3072, torch.bfloat16, "N a multiple of 128"),
    (3072, 3072, torch.float32, "replaces a bf16 GEMM"),
])
def test_check_refuses_a_width_off_the_block_and_a_weight_that_isnt_bf16(n, k, dtype, match):
    with pytest.raises(ValueError, match=match):
        FP8_BLOCK.check(n, k, dtype)


def test_quant_linear_wires_its_buffers_block_and_bias_into_the_op():
    """A wiring check, not a numerics one: on CPU the op is the dequantized reference itself."""
    torch.manual_seed(0)
    linear = nn.Linear(256, 128, bias=True, dtype=torch.bfloat16)
    quantized = QuantLinear.from_linear(linear, FP8_BLOCK)
    x = torch.randn(3, 5, 256, dtype=torch.bfloat16)
    w = dequantize_fp8_block_weight(quantized.weight, quantized.weight_scale_inv)
    expected = (F.linear(x.reshape(15, 256), w) + quantized.bias).reshape(3, 5, 128)
    assert torch.equal(quantized(x), expected), "the op got the buffers in another order, or another block"


@pytest.mark.parametrize("probed", [True, False])
def test_fp8_block_runs_only_where_the_cublas_probe_ran(monkeypatch, probed):
    """A 9.x GPU whose cuBLAS has no block-scaled GEMM (a cu128 torch) would run every large GEMM in w8a16."""
    device = torch.device("cuda", 0)
    monkeypatch.setattr(dense_fp8, "current_platform", CudaPlatform())
    monkeypatch.setitem(dense_fp8._W8A8_OK, device, probed)
    assert (FP8_BLOCK.unavailable_reason(device) is None) is probed


def test_fp8_block_is_refused_on_the_host():
    assert FP8_BLOCK.unavailable_reason(torch.device("cpu")) is not None, "the host has no block-scaled GEMM"


def test_fp8_block_is_refused_on_rocm_without_probing(monkeypatch):
    """ROCm's devices are "cuda" too. The probe there would run cuBLAS's e4m3 GEMM on an AMD GPU."""
    monkeypatch.setattr(dense_fp8, "current_platform", RocmPlatform())
    monkeypatch.setattr(dense_fp8, "_probe_w8a8", lambda device: pytest.fail("probed on ROCm"))
    assert "NVIDIA" in FP8_BLOCK.unavailable_reason(torch.device("cuda", 0))


def test_the_check_probes_once_and_reserves_no_counters(monkeypatch):
    probes = []
    monkeypatch.setattr(dense_fp8, "current_platform", CudaPlatform())
    monkeypatch.setattr(dense_fp8, "_W8A8_OK", {})
    monkeypatch.setattr(dense_fp8, "_COUNTERS", {})
    monkeypatch.setattr(dense_fp8, "_probe_w8a8", lambda device: probes.append(device) or True)
    device = torch.device("cuda", 0)
    assert FP8_BLOCK.unavailable_reason(device) is None and FP8_BLOCK.unavailable_reason(device) is None
    assert probes == [device]
    assert dense_fp8._COUNTERS == {}, "a check that is refused afterwards would leave the counters allocated"


def test_quantizing_a_weight_reserves_the_kernels_counters_on_its_device(monkeypatch):
    """At load, so that the first use inside a graph capture finds them."""
    reserved = []
    monkeypatch.setattr(dense_fp8, "reserve", reserved.append)
    QuantLinear.from_linear(nn.Linear(256, 128, dtype=torch.bfloat16), FP8_BLOCK)
    assert reserved == [torch.device("cpu")]


# -- a checkpoint's weights and scales, dequantized as they stream in -------------------------------

BLOCK_FP8, MXFP8 = Fp8BlockQuantConfig(weight_block_size=(4, 4)), Mxfp8QuantConfig()


def _stored(quant) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """An e4m3 weight, its scales in the dtype ``quant``'s checkpoint holds them in, and the bf16 weight they stand for,
    worked out here an element at a time."""
    g = torch.Generator().manual_seed(3)
    weight = (torch.randn(8, 64, generator=g) * 40).to(FP8_DTYPE)
    if quant is MXFP8:
        scales = torch.randint(110, 135, (8, 2), generator=g, dtype=torch.uint8)
        factors = 2.0 ** (scales.float() - 127)
    else:
        scales = factors = torch.rand(2, 16, generator=g) + 0.1
    (rows, cols), values = quant.weight_block_size, weight.float()
    want = torch.tensor([[float(values[i, j] * factors[i // rows, j // cols]) for j in range(64)] for i in range(8)])
    return weight, scales, want.to(torch.bfloat16)


def _streamed(quant, *tensors: tuple[str, torch.Tensor], keep=None) -> dict[str, torch.Tensor]:
    return dict(dequant_fp8_block_stream(iter(tensors), quant, keep_fp8=keep))


@pytest.mark.parametrize("scales_first", [False, True])
@pytest.mark.parametrize("held", [FP8_DTYPE, torch.uint8], ids=["e4m3", "bytes"])
@pytest.mark.parametrize("quant", [BLOCK_FP8, MXFP8], ids=["fp8", "mxfp8"])
def test_a_weight_in_e4m3_or_its_bytes_meets_its_scales(quant, held, scales_first):
    weight, scales, want = _stored(quant)
    pair = [("a.weight", weight.view(held)), ("a.weight_scale_inv", scales)]
    out = _streamed(quant, *(reversed(pair) if scales_first else pair))
    assert out.keys() == {"a.weight"} and torch.equal(out["a.weight"], want)


def test_mxfp8_scales_are_read_from_bytes_or_native_ue8m0():
    weight, scales, want = _stored(MXFP8)
    out = _streamed(MXFP8, ("a.weight", weight), ("a.weight_scale_inv", scales.view(E8M0_DTYPE)))
    assert torch.equal(out["a.weight"], want)


@pytest.mark.parametrize("held", [FP8_DTYPE, torch.uint8, torch.float8_e5m2, torch.int8], ids=str)
@pytest.mark.parametrize("quant", [BLOCK_FP8, MXFP8], ids=["fp8", "mxfp8"])
def test_a_one_byte_weight_without_its_scales_is_refused(quant, held):
    """Passed on, a plain linear's loader would copy the bytes as numbers."""
    with pytest.raises(ValueError, match=r"unpaired quantized tensors.*'a': \['\.weight'\]"):
        _streamed(quant, ("a.weight", _stored(quant)[0].view(held)), ("b.weight", torch.ones(2, 2)))


@pytest.mark.parametrize("quant, change, error, message", [
    (BLOCK_FP8, lambda w, s: (w, s[:, :-1]), ValueError, "does not match weight"),
    (BLOCK_FP8, lambda w, s: (w, s.to(torch.uint8)), TypeError, "a.weight_scale_inv is torch.uint8"),
    (BLOCK_FP8, lambda w, s: (w, s.to(torch.uint8).view(E8M0_DTYPE)), TypeError, "is torch.float8_e8m0fnu"),
    (MXFP8, lambda w, s: (w, s[:-1]), ValueError, "does not match weight"),
    (MXFP8, lambda w, s: (w, s.view(FP8_DTYPE)), TypeError, "a.weight_scale_inv is torch.float8_e4m3fn"),
    (MXFP8, lambda w, s: (w, 2.0 ** (s.float() - 127)), TypeError, "a.weight_scale_inv is torch.float32"),
    (MXFP8, lambda w, s: (w, s.float()), TypeError, "a.weight_scale_inv is torch.float32"),
    (MXFP8, lambda w, s: (w, s.long()), TypeError, "a.weight_scale_inv is torch.int64"),
    (MXFP8, lambda w, s: (w.view(torch.float8_e5m2), s), TypeError, "a.weight is torch.float8_e5m2"),
], ids=["fp8-shape", "fp8-byte-scales", "fp8-ue8m0-scales", "mxfp8-shape", "mxfp8-e4m3-scales", "mxfp8-fp32-scales",
        "mxfp8-scales-cast-to-fp32", "mxfp8-int64-scales", "e5m2-weight"])
def test_a_pair_the_format_does_not_store_is_refused(quant, change, error, message):
    weight, scales = change(*_stored(quant)[:2])
    with pytest.raises(error, match=message):
        _streamed(quant, ("a.weight", weight), ("a.weight_scale_inv", scales))


@pytest.mark.parametrize("held", [FP8_DTYPE, torch.uint8], ids=["e4m3", "bytes"])
def test_a_kept_pair_goes_on_as_it_is(held):
    weight, scales, _ = _stored(MXFP8)
    out = _streamed(MXFP8, ("a.weight", weight.view(held)), ("a.weight_scale_inv", scales), keep=lambda base: True)
    assert out["a.weight"].dtype == held and torch.equal(out["a.weight"].view(torch.uint8), weight.view(torch.uint8))
    assert out["a.weight_scale_inv"] is scales
