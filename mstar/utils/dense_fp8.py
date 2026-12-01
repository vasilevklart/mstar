"""fp8 block-scale linears, ``x @ (w * s).T``, for the non-expert weights a checkpoint stores as
e4m3 with one fp32 scale per 128 x 128 block: a decode step reads half the bytes of bf16 copies.

Decode batches meet the weights as bf16 (w8a16): a few tokens as fp32 FMAs on weights converted
in registers (fused_moe.decode's per-pair GEMV), more as a bf16 ``tl.dot`` per scale block
(e4m3 to bf16 is exact). The last program of an output tile sums its split-K partials in split
order, so the result does not depend on scheduling. Larger batches quantize x to e4m3 per 128
columns (W8A8): flashinfer's SM90 block-scale GEMM, then cuBLAS's; on a GPU with neither whose
fp8 dots take FNUZ only (gfx942, which loads the weights as FNUZ: ``Fp8Linear.fp8_dtype``), the
Triton W8A8 kernel here, x quantized to the weights' format and the SwiGLU in its epilogue.

Which of these runs is the kernel registry's ``fp8_linear`` op: a GPU's table row for the shape,
the weights' format and the token count where it has one (``mstar/kernels/tables/fp8_linear/``)
and the GPU can run it, else the built-in rule in ``_builtin``.

With ``glu`` the weight is ``[gate; up]`` on its rows and the output ``silu(x @ gate.T) * (x @ up.T)``.
"""
from __future__ import annotations

import bisect
import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from mstar.kernels import Impl, KernelOp, register
from mstar.kernels.registry import on_reset, row_bounds
from mstar.platforms import current_platform
from mstar.utils.fp8_block import FP8_DTYPE

logger = logging.getLogger(__name__)

# The built-in rule: tokens up to which w8a16 is the fastest (H100); the shared expert's small
# GEMMs keep it longer. Above, flashinfer's GEMM up to _FI_MAX_TOKENS, cuBLAS's beyond (FNUZ
# weights: the Triton W8A8 kernel). A GPU where that differs has its rows in the fp8_linear table.
_W8A16_MAX_TOKENS = 32
_W8A16_MAX_TOKENS_BY_SHAPE = {(256, 6144, True): 128, (6144, 256, False): 128}
_FI_MAX_TOKENS = 512
# block-scaled fp8 in torch's scaled_mm (1x128 activations, 128x128 weights), probed per device:
# the API exists from torch 2.10 but raises off SM90 or on a cuBLASLt before 12.9 (cu128 builds)
_W8A8_API = hasattr(F, "scaled_mm") and hasattr(F, "ScalingType")
_W8A8_OK: dict[torch.device, bool] = {}
_FI_OK: dict[torch.device, bool] = {}
# the e4m3 format each GPU multiplies (current_platform.fp8_dtype), asked once per device
_NATIVE: dict[torch.device, torch.dtype | None] = {}
# a table row's config keys: w8a16 (TB on dot rows only), the Triton W8A8 kernel, AMD's options
_W8A16_KEYS = frozenset({"DOT", "BN", "BK", "SPLIT", "STAGES", "num_warps"})
_W8A8_KEYS = frozenset({"BM", "BN", "GROUP_M", "STAGES", "num_warps"})
_HIP_KEYS = frozenset({"waves_per_eu", "matrix_instr_nonkdim", "kpack"})
# Split-K arrival counters, one per output tile; every launch leaves them at zero.
_COUNTERS: dict[torch.device, torch.Tensor] = {}
_MAX_TILES = 4096


def _w8a16_unavailable(target) -> str | None:
    return None if target.device.type == "cuda" else f"needs a GPU, not {target.device.type}"


def _fi_unavailable(target) -> str | None:
    reserve(target.device)
    return None if _FI_OK.get(target.device) else "flashinfer's SM90 block-scale GEMM does not run here"


def _cublas_unavailable(target) -> str | None:
    reserve(target.device)
    return None if _W8A8_OK.get(target.device) else "cuBLAS's block-scaled GEMM does not run here"


def _triton_w8a8_unavailable(target) -> str | None:
    if target.device.type != "cuda":
        return f"needs a GPU, not {target.device.type}"
    native = current_platform.fp8_dtype(target.device)
    return None if target.dtype == native else f"this GPU multiplies {native} fp8, not {target.dtype}"


FP8_LINEAR = register(KernelOp(
    name="fp8_linear", shape=("N", "K", "glu"), bucket="M",
    impls=(
        Impl("w8a16", _w8a16_unavailable,
             doc="the Triton kernel here; its config is the tile (DOT, BN, BK, SPLIT, STAGES, num_warps[, TB]), "
                 "none for the built-in tile of the token count"),
        Impl("flashinfer", _fi_unavailable, doc="flashinfer's SM90 block-scale GEMM, x quantized per 128 columns"),
        Impl("cublas", _cublas_unavailable, doc="cuBLAS's block-scaled GEMM, x quantized per 128 columns"),
        Impl("triton_w8a8", _triton_w8a8_unavailable,
             doc="the Triton W8A8 kernel here, x quantized per 128 columns to the weights' format, which the "
                 "GPU must multiply; its config is the tile (BM, BN, GROUP_M, STAGES, num_warps, AMD's "
                 "options), none for the built-in tile"),
    ),
    doc="a block-fp8 (128 x 128 scales) dense linear: N outputs (per half with glu), K inputs, glu 1 for "
        "a [gate; up] weight's SwiGLU; keyed by the weights' e4m3 format; rows by token count",
))
# (device, N, K, glu, fp8 dtype) -> the table's (row bounds, choices), or None where no table has it
_ROWS: dict[tuple, tuple[tuple[int, ...], tuple] | None] = {}
on_reset(_ROWS.clear)
on_reset(_NATIVE.clear)


@triton.jit
def _epilogue(acc, out, n0, t, live_t, N_OUT, BN: tl.constexpr, TB: tl.constexpr,
              GLU: tl.constexpr):
    """Store ``acc [rows, TB]`` (gate rows then up rows under GLU) as ``out[t, n0 + row]``."""
    n = n0 + tl.arange(0, BN)
    if GLU:
        g, u = tl.split(tl.permute(tl.reshape(acc, [2, BN, TB]), [1, 2, 0]))
        acc = g * tl.sigmoid(g) * u
    tl.store(out + t[None, :].to(tl.int64) * N_OUT + n[:, None],
             acc.to(out.dtype.element_ty), mask=live_t[None, :] & (n[:, None] < N_OUT))


@triton.jit
def _as_fp8(raw, FNUZ: tl.constexpr):
    """Weight bytes as their e4m3 format: gfx942's FNUZ, else the OCP one."""
    if FNUZ:
        w8 = raw.to(tl.float8e4b8, bitcast=True)
    else:
        w8 = raw.to(tl.float8e4nv, bitcast=True)
    return w8


@triton.jit
def _dot_loop(x, w, s, rows, live_n, t, live_t, k_lo, n0, K: tl.constexpr, I: tl.constexpr,
              BO: tl.constexpr, BI: tl.constexpr, BN: tl.constexpr, R: tl.constexpr,
              BK: tl.constexpr, SB: tl.constexpr, TB: tl.constexpr, KS: tl.constexpr,
              GLU: tl.constexpr, STAGES: tl.constexpr, FNUZ: tl.constexpr):
    """``[R, TB]`` partial over K columns ``[k_lo, k_lo + KS)``: steps of BK made of BK / SB
    dots of SB columns, each inside one scale block (a half's BN rows sit in one row block,
    so one scale per half). Weight rows sit on the dot's M side and tokens on its N side
    (TB >= 16)."""
    kk = tl.arange(0, SB)
    w_row = w + rows[:, None].to(tl.int64) * K + kk[None, :]
    x_row = x + t[:, None].to(tl.int64) * K + kk[None, :]
    sg_row = s + (n0 // BO) * (K // BI)
    su_row = s + ((I + n0) // BO) * (K // BI)
    up = tl.arange(0, R) >= BN
    acc = tl.zeros([R, TB], tl.float32)
    for k0 in tl.range(k_lo, k_lo + KS, BK, num_stages=STAGES):
        for j in tl.static_range(BK // SB):
            k = k0 + j * SB
            wk = tl.load(w_row + k, mask=live_n[:, None], other=0)
            wk = _as_fp8(wk, FNUZ).to(tl.bfloat16)
            xk = tl.load(x_row + k, mask=live_t[:, None], other=0.0)
            d = tl.dot(wk, tl.trans(xk))
            sg = tl.load(sg_row + k // BI)
            if GLU:
                acc += d * tl.where(up, tl.load(su_row + k // BI), sg)[:, None]
            else:
                acc += d * sg
    return acc


@triton.jit
def _block_scales(row, k0, kk, BK: tl.constexpr, BI: tl.constexpr):
    """Each of BK columns' block scale from one scale row: BK / BI loads, selected in
    registers (a per-column gather costs a load per element)."""
    sv = tl.load(row + k0 // BI)
    for j in tl.static_range(1, BK // BI):
        sv = tl.where(kk >= j * BI, tl.load(row + k0 // BI + j), sv)
    return sv


@triton.jit
def _fma_token(acc_g, acc_u, x, t, M, k0, kk, wg, wu, sg, su, K: tl.constexpr,
               GLU: tl.constexpr):
    xv = tl.load(x + t * K + k0 + kk, mask=(kk < K) & (t < M), other=0.0).to(tl.float32)
    acc_g += wg * (xv * sg)[None, :]
    if GLU:
        acc_u += wu * (xv * su)[None, :]
    return acc_g, acc_u


@triton.jit
def _fma_out(out, part, g, u, t, M, n0, N_OUT, BN: tl.constexpr, TB: tl.constexpr,
             SPLIT: tl.constexpr, GLU: tl.constexpr):
    """Token t's result: the output, or with SPLIT its partial rows (gate, then up)."""
    r = tl.arange(0, BN)
    n = n0 + r
    gs = tl.sum(g, 1)
    if SPLIT == 1:
        if GLU:
            gs = gs * tl.sigmoid(gs) * tl.sum(u, 1)
        tl.store(out + t * N_OUT + n, gs.to(out.dtype.element_ty), mask=(n < N_OUT) & (t < M))
    else:
        tl.store(part + r * TB + t, gs, mask=t < M)
        if GLU:
            tl.store(part + (BN + r) * TB + t, tl.sum(u, 1), mask=t < M)


@triton.jit
def _fma_tile(x, w, s, out, part, n0, live, k_lo, M, N_OUT, K: tl.constexpr,
              I: tl.constexpr, BO: tl.constexpr, BI: tl.constexpr, BN: tl.constexpr,
              BK: tl.constexpr, TB: tl.constexpr, KS: tl.constexpr, SPLIT: tl.constexpr,
              GLU: tl.constexpr, STAGES: tl.constexpr, FNUZ: tl.constexpr):
    """``_dot_loop``'s tile for up to 4 tokens, as fused_moe.decode's per-pair GEMV: fp32 FMAs on
    the weights straight from global memory into one [BN, BK] accumulator per token (and
    per half under GLU), each column's block scale folded into x in fp32 (a half's BN rows
    sit in one row block), summed over K once at the end."""
    kk = tl.arange(0, BK)
    wg_row = w + (n0 + tl.arange(0, BN))[:, None].to(tl.int64) * K + kk[None, :]
    sg_row = s + (n0 // BO) * (K // BI)
    su_row = s + ((I + n0) // BO) * (K // BI)
    UB: tl.constexpr = BN if GLU else 1
    UK: tl.constexpr = BK if GLU else 1
    g0 = tl.zeros([BN, BK], tl.float32)
    g1 = tl.zeros([BN if TB > 1 else 1, BK if TB > 1 else 1], tl.float32)
    g2 = tl.zeros([BN if TB > 2 else 1, BK if TB > 2 else 1], tl.float32)
    g3 = tl.zeros([BN if TB > 3 else 1, BK if TB > 3 else 1], tl.float32)
    u0 = tl.zeros([UB, UK], tl.float32)
    u1 = tl.zeros([UB if TB > 1 else 1, UK if TB > 1 else 1], tl.float32)
    u2 = tl.zeros([UB if TB > 2 else 1, UK if TB > 2 else 1], tl.float32)
    u3 = tl.zeros([UB if TB > 3 else 1, UK if TB > 3 else 1], tl.float32)
    for k0 in tl.range(k_lo, k_lo + KS, BK, num_stages=STAGES):
        wg = tl.load(wg_row + k0, mask=live[:, None], other=0)
        wg = _as_fp8(wg, FNUZ).to(tl.float32)
        sg = _block_scales(sg_row, k0, kk, BK, BI)
        wu = wg
        su = sg
        if GLU:
            wu = tl.load(wg_row + I * K + k0, mask=live[:, None], other=0)
            wu = _as_fp8(wu, FNUZ).to(tl.float32)
            su = _block_scales(su_row, k0, kk, BK, BI)
        g0, u0 = _fma_token(g0, u0, x, 0, M, k0, kk, wg, wu, sg, su, K, GLU)
        if TB > 1:
            g1, u1 = _fma_token(g1, u1, x, 1, M, k0, kk, wg, wu, sg, su, K, GLU)
        if TB > 2:
            g2, u2 = _fma_token(g2, u2, x, 2, M, k0, kk, wg, wu, sg, su, K, GLU)
            g3, u3 = _fma_token(g3, u3, x, 3, M, k0, kk, wg, wu, sg, su, K, GLU)
    _fma_out(out, part, g0, u0, 0, M, n0, N_OUT, BN, TB, SPLIT, GLU)
    if TB > 1:
        _fma_out(out, part, g1, u1, 1, M, n0, N_OUT, BN, TB, SPLIT, GLU)
    if TB > 2:
        _fma_out(out, part, g2, u2, 2, M, n0, N_OUT, BN, TB, SPLIT, GLU)
        _fma_out(out, part, g3, u3, 3, M, n0, N_OUT, BN, TB, SPLIT, GLU)


@triton.jit
def _w8a16_kernel(x, w, s, out, part, cnt, M, N_OUT,
                  K: tl.constexpr, I: tl.constexpr, BO: tl.constexpr, BI: tl.constexpr,
                  BN: tl.constexpr, BK: tl.constexpr, SB: tl.constexpr, TB: tl.constexpr,
                  SPLIT: tl.constexpr, GLU: tl.constexpr, DOT: tl.constexpr,
                  STAGES: tl.constexpr, FNUZ: tl.constexpr):
    """Program (output tile, K split, token tile): BN output columns (and their up rows under
    GLU) for TB tokens over K / SPLIT. FNUZ: the weight bytes are e4m3fnuz, else e4m3fn."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    R: tl.constexpr = 2 * BN if GLU else BN
    r = tl.arange(0, R)
    n0 = pid_n * BN
    live_n = (n0 + r % BN) < N_OUT
    t = pid_m * TB + tl.arange(0, TB)
    live_t = t < M
    KS: tl.constexpr = K // SPLIT
    out_tile = pid_m * tl.num_programs(0) + pid_n
    tile = (part + out_tile.to(tl.int64) * (SPLIT * R * TB) + r[:, None] * TB
            + tl.arange(0, TB)[None, :])
    if DOT:
        if GLU:
            rows = tl.where(r < BN, n0 + r, I + n0 + r - BN)
        else:
            rows = n0 + r
        acc = _dot_loop(x, w, s, rows, live_n, t, live_t, pid_k * KS, n0, K, I, BO, BI, BN, R,
                        BK, SB, TB, KS, GLU, STAGES, FNUZ)
        if SPLIT == 1:
            _epilogue(acc, out, n0, t, live_t, N_OUT, BN, TB, GLU)
        else:
            tl.store(tile + pid_k * (R * TB), acc, mask=live_t[None, :])
    else:
        _fma_tile(x, w, s, out,
                  part + (out_tile.to(tl.int64) * SPLIT + pid_k) * (R * TB), n0,
                  (n0 + tl.arange(0, BN)) < N_OUT, pid_k * KS, M, N_OUT, K, I, BO, BI, BN,
                  BK, TB, KS, SPLIT, GLU, STAGES, FNUZ)
    if SPLIT > 1:
        tl.debug_barrier()
        if tl.atomic_add(cnt + out_tile, 1, sem="acq_rel") == SPLIT - 1:
            acc = tl.zeros([R, TB], tl.float32)
            for k in tl.static_range(SPLIT):
                acc += tl.load(tile + k * (R * TB), mask=live_t[None, :], other=0.0,
                               cache_modifier=".cg")
            _epilogue(acc, out, n0, t, live_t, N_OUT, BN, TB, GLU)
            tl.atomic_xchg(cnt + out_tile, 0)


@triton.jit
def _triton_w8a8_kernel(a, a_scale, w, s, out, M, N_OUT, K, I,
                        BO: tl.constexpr, BI: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                        GROUP_M: tl.constexpr, GLU: tl.constexpr, STAGES: tl.constexpr):
    """Program: a ``[BM, BN]`` output tile (and its up columns under GLU, I rows down the
    weight) over all of K, one scale block (BI columns) a step: an fp8 dot of the quantized
    activations ``a`` with the weight, both in the GPU's e4m3 format, times each token's group
    scale and each output row's block scale. GROUP_M row tiles walk each column tile in turn,
    so neighbouring programs share weight tiles in L2."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    per_group = GROUP_M * tl.cdiv(N_OUT, BN)
    first_m = (pid // per_group) * GROUP_M
    rows_m = tl.minimum(tiles_m - first_m, GROUP_M)
    pid_m = first_m + (pid % per_group) % rows_m
    pid_n = (pid % per_group) // rows_m
    t = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    live_t = t < M
    live_n = n < N_OUT
    kk = tl.arange(0, BI)
    blocks = K // BI
    a_row = a + t[:, None].to(tl.int64) * K + kk[None, :]
    as_row = a_scale + t.to(tl.int64) * blocks
    wg_col = w + n[None, :].to(tl.int64) * K + kk[:, None]
    wu_col = w + (I + n)[None, :].to(tl.int64) * K + kk[:, None]
    sg_row = s + (n // BO) * blocks
    su_row = s + ((I + n) // BO) * blocks
    acc = tl.zeros([BM, BN], tl.float32)
    acc_u = tl.zeros([BM, BN], tl.float32)
    for kb in tl.range(0, blocks, num_stages=STAGES):
        x = tl.load(a_row + kb * BI, mask=live_t[:, None], other=0.0)
        xs = tl.load(as_row + kb, mask=live_t, other=0.0)
        wg = tl.load(wg_col + kb * BI, mask=live_n[None, :], other=0.0)
        sg = tl.load(sg_row + kb, mask=live_n, other=0.0)
        acc += tl.dot(x, wg) * xs[:, None] * sg[None, :]
        if GLU:
            wu = tl.load(wu_col + kb * BI, mask=live_n[None, :], other=0.0)
            su = tl.load(su_row + kb, mask=live_n, other=0.0)
            acc_u += tl.dot(x, wu) * xs[:, None] * su[None, :]
    if GLU:
        acc = acc * tl.sigmoid(acc) * acc_u
    tl.store(out + t[:, None].to(tl.int64) * N_OUT + n[None, :], acc.to(out.dtype.element_ty),
             mask=live_t[:, None] & live_n[None, :])


def reserve(device: torch.device | str) -> None:
    """Allocate the split-K counters for ``device`` and probe flashinfer's and cuBLAS's GEMMs
    there (which loads them), outside any graph capture."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda" and device not in _COUNTERS:
        _COUNTERS[device] = torch.zeros(_MAX_TILES, dtype=torch.int32, device=device)
        _FI_OK[device] = _probe_fi(device)
        _W8A8_OK[device] = _probe_w8a8(device)


def _probe_w8a8(device: torch.device) -> bool:
    """cuBLAS's block-scaled GEMM runs here; else the large tiles take a Triton kernel."""
    if not _W8A8_API:
        return False
    try:
        x = torch.zeros(4, 128, dtype=torch.bfloat16, device=device)
        _w8a8(x, torch.zeros(128, 128, dtype=torch.uint8, device=device),
              torch.ones(1, 1, device=device), (128, 128), False)
        return True
    except Exception as exc:  # noqa: BLE001 - NotImplementedError off SM90 / old cuBLASLt
        logger.warning("cuBLAS block-scaled fp8 GEMM unavailable (%r); dense fp8 above %d "
                       "tokens takes a Triton kernel (W8A8 on FNUZ weights, else w8a16)", exc,
                       _FI_MAX_TOKENS)
        return False


def _probe_fi(device: torch.device) -> bool:
    """flashinfer's SM90 block-scale GEMM runs here (and is loaded before any capture)."""
    if current_platform.cuda_capability(device) != (9, 0):
        return False
    try:
        from flashinfer.gemm import fp8_blockscale_gemm_sm90

        w = torch.zeros(128, 128, dtype=FP8_DTYPE, device=device)
        fp8_blockscale_gemm_sm90(torch.zeros(64, 128, dtype=torch.bfloat16, device=device), w,
                                 None, torch.ones(1, 1, device=device))
        return True
    except Exception:  # noqa: BLE001 — not built for this GPU / version: cuBLAS instead
        return False


def _counters(device: torch.device) -> torch.Tensor:
    if device not in _COUNTERS:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "dense_fp8 split-K counters must be reserved before graph capture "
                "(dense_fp8.reserve at load)")
        reserve(device)
    return _COUNTERS[device]


# GLM-5.2's linears at one TP8 rank, (output columns, K, glu) -> tokens bucket -> (DOT, BN, BK,
# SPLIT, STAGES, warps[, TB]), the fastest of a sweep on H100 (cold graph replay).
_FMA, _DOT = False, True
_TILES = {
    (2624, 6144, False): {  # q_a + kv_a, replicated
        1: (_FMA, 8, 512, 1, 4, 4), 2: (_FMA, 8, 512, 1, 4, 2), 4: (_DOT, 32, 128, 8, 3, 2),
        16: (_DOT, 64, 128, 16, 2, 4), 32: (_DOT, 64, 128, 8, 3, 4),
        64: (_DOT, 64, 128, 8, 2, 4)},
    (2048, 2048, False): {  # q_b
        1: (_FMA, 8, 512, 1, 4, 2), 2: (_FMA, 8, 512, 1, 4, 2), 4: (_FMA, 8, 256, 1, 4, 2),
        16: (_DOT, 32, 128, 4, 3, 2), 32: (_DOT, 64, 128, 4, 3, 4),
        64: (_DOT, 64, 128, 4, 3, 4, 32)},
    (6144, 2048, False): {  # o_proj
        1: (_FMA, 8, 512, 1, 3, 2), 2: (_FMA, 8, 256, 1, 4, 2), 4: (_DOT, 64, 128, 4, 3, 4),
        16: (_DOT, 64, 128, 8, 2, 2), 32: (_DOT, 64, 128, 4, 3, 4),
        64: (_DOT, 64, 128, 4, 3, 4)},
    (256, 6144, True): {  # shared expert gate/up
        1: (_FMA, 8, 256, 8, 3, 2), 2: (_FMA, 8, 256, 8, 4, 2), 4: (_DOT, 16, 128, 16, 2, 2),
        16: (_DOT, 16, 128, 16, 3, 4), 32: (_DOT, 16, 128, 8, 3, 4),
        64: (_DOT, 32, 128, 16, 3, 4, 32)},
    (6144, 256, False): {  # shared expert down
        1: (_FMA, 8, 256, 1, 2, 2), 2: (_FMA, 16, 128, 1, 3, 2), 4: (_DOT, 32, 128, 1, 5, 2),
        16: (_DOT, 32, 128, 1, 4, 2), 32: (_DOT, 64, 256, 1, 3, 4),
        64: (_DOT, 64, 128, 1, 3, 4)},
    (1536, 6144, True): {  # dense-layer gate/up
        1: (_FMA, 8, 512, 1, 5, 2), 2: (_FMA, 8, 256, 1, 5, 2), 4: (_DOT, 32, 128, 8, 3, 4),
        16: (_DOT, 32, 128, 8, 3, 4), 32: (_DOT, 32, 128, 8, 3, 4),
        64: (_DOT, 32, 128, 8, 2, 4)},
    (6144, 1536, False): {  # dense-layer down
        1: (_FMA, 8, 512, 1, 3, 2), 2: (_FMA, 16, 256, 1, 4, 2), 4: (_DOT, 64, 128, 4, 3, 4),
        16: (_DOT, 64, 128, 4, 3, 4), 32: (_DOT, 64, 128, 4, 3, 4),
        64: (_DOT, 64, 128, 4, 3, 4)},
}


def _w8a16_tiles(M: int, N: int, K: int, glu: bool, block_size=(128, 128)) -> dict:
    """The swept config for GLM-5.2's shapes; otherwise FMA up to 2 tokens and dot above,
    splitting K until about 128 programs cover the SMs."""
    bucket = next(b for b in (1, 2, 4, 16, 32, 64) if M <= b or b == 64)
    tiled = _TILES.get((N, K, glu), {}).get(bucket) if tuple(block_size) == (128, 128) else None
    if tiled is not None:
        dot, bn, bk, split, stages, warps, *tb = tiled
        return dict(DOT=dot, BN=bn, BK=bk, SPLIT=split, STAGES=stages, num_warps=warps,
                    **(dict(TB=tb[0]) if tb else {}))
    bk = 128
    while K % bk:
        bk //= 2
    dot = M > 2 and bk >= 16
    bn = min(32 if dot else 8, block_size[0])
    tiles = triton.cdiv(N, bn)
    split = 1
    while tiles * split < 128 and K % (2 * split * bk) == 0 and K // (2 * split) >= 512:
        split *= 2
    return dict(DOT=dot, BN=bn, BK=bk, SPLIT=split, STAGES=3, num_warps=4)


def _w8a16(x, w, s, block_size, glu, cfg=None, fp8_dtype=FP8_DTYPE):
    M, K = x.shape
    N = w.shape[0] // 2 if glu else w.shape[0]
    bo, bi = block_size
    cfg = dict(cfg or _w8a16_tiles(M, N, K, glu, block_size))
    if current_platform.is_rocm():
        # a gfx942 CU has 64 KiB of LDS (an H100 SM 228 KiB): the H100-swept stages overflow it
        cfg["STAGES"] = min(cfg["STAGES"], 2)
    bn, bk, split, dot = cfg.pop("BN"), cfg.pop("BK"), cfg.pop("SPLIT"), cfg.pop("DOT", True)
    sb = min(bk, bi)  # each dot stays inside one scale block
    assert bk % sb == 0 and bi % sb == 0 and K % (split * bk) == 0 and bo % bn == 0
    assert not glu or N % bn == 0
    if dot:  # token tiles of up to 64
        tb = cfg.pop("TB", min(64, max(16, triton.next_power_of_2(M))))
    else:  # the FMA tile keeps one accumulator per token: up to 4
        tb = triton.next_power_of_2(M)
        assert tb <= 4 and (bk % bi == 0 or bi % bk == 0)
    tiles, m_tiles = triton.cdiv(N, bn), triton.cdiv(M, tb)
    if tiles * m_tiles > _MAX_TILES:  # enough programs without splitting K
        split = 1
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    rows = 2 * bn if glu else bn
    if split > 1:
        part = torch.empty(tiles * m_tiles * split * rows * tb, dtype=torch.float32,
                           device=x.device)
        cnt = _counters(x.device)
    else:
        part = cnt = out  # unused
    _w8a16_kernel[(tiles, split, m_tiles)](
        x, w.view(torch.uint8), s, out, part, cnt, M, N, K=K, I=N if glu else 0, BO=bo, BI=bi,
        BN=bn, BK=bk, SB=sb, TB=tb, SPLIT=split, GLU=glu, DOT=dot,
        FNUZ=fp8_dtype == torch.float8_e4m3fnuz, **cfg)
    return out


def _triton_w8a8_tiles(M: int, N: int) -> dict:
    """The Triton W8A8 kernel's built-in tile: token rows to fit the batch (16 to 128), 128
    output columns, two pipeline stages."""
    bm = min(128, max(16, triton.next_power_of_2(M)))
    return dict(BM=bm, BN=128 if N >= 128 else 64, GROUP_M=8, STAGES=2,
                num_warps=8 if bm >= 128 else 4)


def _triton_w8a8(x, w, s, block_size, glu, fp8_dtype, cfg=None):
    """The Triton W8A8 kernel here: x group-quantized per 128 columns to ``fp8_dtype`` (the
    weight's format, one the GPU multiplies), one fp8 dot per scale block, SwiGLU in the
    epilogue. ``cfg``: the tile (BM, BN, GROUP_M, STAGES, num_warps, AMD's options)."""
    from mstar.utils.fused_moe.prefill import _group_quant

    M, K = x.shape
    N = w.shape[0] // 2 if glu else w.shape[0]
    bo, bi = block_size
    assert K % bi == 0 and (not glu or N % bo == 0)
    cfg = dict(cfg or _triton_w8a8_tiles(M, N))
    if current_platform.is_rocm():
        cfg["STAGES"] = min(cfg["STAGES"], 2)  # a gfx942 CU's 64 KiB of LDS, as in _w8a16
    bm, bn = cfg.pop("BM"), cfg.pop("BN")
    a, a_scale = _group_quant(x, bi, fp8_dtype=fp8_dtype)
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    _triton_w8a8_kernel[(triton.cdiv(M, bm) * triton.cdiv(N, bn),)](
        a, a_scale, w.view(fp8_dtype), s, out, M, N, K, N if glu else 0, BO=bo, BI=bi, BM=bm,
        BN=bn, GLU=glu, **cfg)
    return out


def _w8a8(x, w, s, block_size, glu):
    """cuBLAS's block-scaled fp8 GEMM: x group-quantized to e4m3 per 128 columns
    (fused_moe.prefill's kernel), the weight's 128 x 128 scales as they are. cuBLAS wants the
    activation scales token-major with the token count a multiple of 4 (x is zero-padded) and
    the weight's K blocks padded to a multiple of 4."""
    from mstar.utils.fused_moe.kernels import act_and_mul_triton
    from mstar.utils.fused_moe.prefill import _group_quant

    M, K = x.shape
    kb = K // block_size[1]
    xp = F.pad(x, (0, 0, 0, -M % 4)) if M % 4 else x
    a, a_scale = _group_quant(xp, block_size[1])
    s = F.pad(s, (0, -kb % 4)) if kb % 4 else s
    h = F.scaled_mm(a, w.view(FP8_DTYPE).t(), a_scale.t().contiguous().t(),
                    F.ScalingType.BlockWise1x128, s.t(), F.ScalingType.BlockWise128x128,
                    output_dtype=x.dtype)[:M]
    if not glu:
        return h
    out = torch.empty(M, h.shape[1] // 2, dtype=x.dtype, device=x.device)
    act_and_mul_triton(h, out, activation="silu")
    return out


def _fi(x, w, s, glu):
    """flashinfer's SM90 block-scale GEMM; it group-quantizes x per 128 columns itself."""
    from flashinfer.gemm import fp8_blockscale_gemm_sm90

    from mstar.utils.fused_moe.kernels import act_and_mul_triton

    h = fp8_blockscale_gemm_sm90(x, w.view(FP8_DTYPE), None, s)
    if not glu:
        return h
    out = torch.empty(h.shape[0], h.shape[1] // 2, dtype=x.dtype, device=x.device)
    act_and_mul_triton(h, out, activation="silu")
    return out


def _table_rows(device: torch.device, n: int, k: int, glu: bool, fp8_dtype=FP8_DTYPE):
    """The fp8_linear table's rows for this shape and weight format on ``device``, looked up
    once, or None."""
    key = (device, n, k, glu, fp8_dtype)
    if key not in _ROWS:
        entry = FP8_LINEAR.lookup(fp8_dtype, {"N": n, "K": k, "glu": int(glu)}, device)
        if entry is not None:
            _check_rows(entry)
        _ROWS[key] = None if entry is None else (row_bounds(entry.rows), tuple(c for _, c in entry.rows))
    return _ROWS[key]


def _check_rows(entry) -> None:
    """Refuse, at lookup, a row whose tile its kernel would refuse at launch: missing or unknown
    keys (AMD's options aside), or an FMA tile (one accumulator per token) above 4 tokens."""
    for m, choice in entry.rows:
        cfg = choice.config
        if cfg is None or choice.impl not in ("w8a16", "triton_w8a8"):
            continue
        keys = set(cfg) - _HIP_KEYS
        if choice.impl == "triton_w8a8":
            ok = keys == _W8A8_KEYS
        else:
            fma = not cfg.get("DOT", True)
            ok = _W8A16_KEYS <= keys <= _W8A16_KEYS | ({"TB"} if not fma else set())
            ok = ok and not (fma and (m is None or m > 4))
        if not ok:
            raise ValueError(f"{entry.source}: fp8_linear row {m or '*'} ({choice.impl}) has a tile "
                             f"its kernel would refuse: {dict(cfg)}")


def _native(device: torch.device, fp8_dtype: torch.dtype) -> bool:
    """The GPU multiplies ``fp8_dtype`` (the Triton W8A8 kernel runs on these weights)."""
    if device not in _NATIVE:
        _NATIVE[device] = current_platform.fp8_dtype(device)
    return _NATIVE[device] == fp8_dtype


def _runs(impl: str, device: torch.device, fp8_dtype: torch.dtype) -> bool:
    """A table row's implementation runs here on weights in ``fp8_dtype``: flashinfer's and
    cuBLAS's GEMMs read e4m3fn only."""
    if impl == "w8a16":
        return True
    if impl == "triton_w8a8":
        return _native(device, fp8_dtype)
    if fp8_dtype != FP8_DTYPE:
        return False
    return bool((_FI_OK if impl == "flashinfer" else _W8A8_OK).get(device))


def _builtin(device: torch.device, n: int, k: int, glu: bool, m: int, fp8_dtype=FP8_DTYPE) -> str:
    """GLM-5.2's dispatch on any GPU: w8a16 up to its token limit; above, on weights in a GPU's
    own format other than e4m3fn (gfx942's FNUZ, converted at load) the Triton W8A8 kernel;
    else flashinfer to _FI_MAX_TOKENS where it runs, then cuBLAS where it runs, else w8a16."""
    if m <= _W8A16_MAX_TOKENS_BY_SHAPE.get((n, k, glu), _W8A16_MAX_TOKENS):
        return "w8a16"
    if fp8_dtype != FP8_DTYPE:
        return "triton_w8a8" if _native(device, fp8_dtype) else "w8a16"
    if m <= _FI_MAX_TOKENS and _FI_OK.get(device):
        return "flashinfer"
    return "cublas" if _W8A8_OK.get(device) else "w8a16"


def _choose(device: torch.device, n: int, k: int, glu: bool, m: int, block_size=(128, 128),
            fp8_dtype=FP8_DTYPE):
    """``(implementation, config)`` for ``m`` tokens on weights in ``fp8_dtype``: the table's row
    where it names one that runs on ``device`` (a row without a config takes the built-in tile),
    else the built-in rule. The table is keyed by 128 x 128 scale blocks; any other block runs
    w8a16."""
    if tuple(block_size) != (128, 128):
        return "w8a16", None
    rows = _table_rows(device, n, k, glu, fp8_dtype) if device.type == "cuda" else None
    if rows is not None:
        bounds, choices = rows
        choice = choices[bisect.bisect_left(bounds, m)]
        if _runs(choice.impl, device, fp8_dtype):
            return choice.impl, choice.config
    return _builtin(device, n, k, glu, m, fp8_dtype), None


def _linear(x, w, s, block_size, glu, fp8_dtype=FP8_DTYPE):
    x = x.contiguous()
    assert x.dtype == torch.bfloat16 and w.dtype in (torch.uint8, fp8_dtype)
    assert fp8_dtype in (FP8_DTYPE, torch.float8_e4m3fnuz), fp8_dtype
    assert w.is_contiguous() and s.is_contiguous() and s.dtype == torch.float32
    M, K = x.shape
    N = w.shape[0] // 2 if glu else w.shape[0]
    if M == 0:
        return x.new_empty(0, N)
    impl, config = _choose(x.device, N, K, glu, M, block_size, fp8_dtype)
    if impl == "flashinfer":
        return _fi(x, w, s, glu)
    if impl == "cublas":
        return _w8a8(x, w, s, block_size, glu)
    if impl == "triton_w8a8":
        return _triton_w8a8(x, w, s, block_size, glu, fp8_dtype, config)
    return _w8a16(x, w, s, block_size, glu, config, fp8_dtype)


@torch.library.custom_op("mstar::fp8_block_linear", mutates_args=())
def fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, block_n: int,
               block_k: int, glu: bool, fp8_dtype: torch.dtype) -> torch.Tensor:
    """``(M, K) -> (M, N)``; an opaque op to dynamo, so compiled graphs keep it whole."""
    return _linear(x, weight, scale, (block_n, block_k), glu, fp8_dtype)


@fp8_linear.register_fake
def _(x, weight, scale, block_n, block_k, glu, fp8_dtype):
    return x.new_empty(x.shape[0], weight.shape[0] // 2 if glu else weight.shape[0])


def linear(x, weight, scale, block_size, glu=False, fp8_dtype=FP8_DTYPE):
    """``x (..., K) @ (weight * scale).T`` (or its SwiGLU with ``glu``) on CUDA, in x.dtype.
    ``fp8_dtype``: the e4m3 format of the weight bytes (``Fp8Linear.fp8_dtype``)."""
    lead = x.shape[:-1]
    y = fp8_linear(x.reshape(-1, x.shape[-1]), weight, scale, block_size[0], block_size[1], glu,
                   fp8_dtype)
    return y.view(*lead, y.shape[-1])
