"""Fused hyper-connection reads (Triton) for models whose residual is ``m`` parallel streams that a block's write adds
its output to, each with its gain, mixing no streams (Hy4-flash's iHC; an mHC's stream mix is not here): a block's
read of the streams and the norm after it in two launches, the previous block's write folded in.

A site's read of ``streams (T, m, D)``: ``mix = (flat @ fn.T) * rsqrt(mean(flat ** 2) + rms_eps)`` over the flattened
streams ``flat (T, m D)`` in fp32, the pre gains ``sigmoid(mix[:m] * scale[0] + base[:m]) + hc_eps`` and, at a block's
site, the post gains ``magnitude * sigmoid(mix[m:] * scale[1] + base[m:]) + hc_eps``. The block's input is
``sum_s pre[s] * streams[s]`` in fp32, rounded to the streams' dtype, then RMS-normed with the block's norm weight.
A read given ``write=(post, y)`` first writes the previous block's output back, ``streams + post[s] * y`` in fp32
rounded to the streams' dtype, and returns those streams. A head read (``magnitude`` None) has the pre gains alone.

Launch one sums each slice of the streams' channels into per-slice partials of the mix and the sum of squares (after
the write); launch two finishes the gains, collapses and norms. The torch code each model keeps is the reference.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover -- no Triton: the models' torch code serves
    triton = None

# channels per program of the mix, and per step of the collapse
_CH = 128
_BD = 1024
# from this many rows the mix runs by blocks of _BR rows (`_mix_rows_kernel`)
_ROWS_FROM, _BR = 64, 16


def available(streams: torch.Tensor) -> bool:
    """Whether the kernels serve these streams: on the GPU, in a 16-bit dtype."""
    return triton is not None and streams.is_cuda and streams.dtype in (torch.bfloat16, torch.float16)


if triton is not None:

    @triton.jit
    def _mix_kernel(
        x_ptr, y_ptr, post_ptr, out_ptr, fn_ptr, part_ptr,
        D: tl.constexpr, M: tl.constexpr, MIX: tl.constexpr, MIXP: tl.constexpr, CH: tl.constexpr,
        NSPLIT: tl.constexpr, WRITE: tl.constexpr,
    ):
        """Program (t, split): row t's mix and sum of squares over channels [split CH, split CH + CH) of every
        stream, after the write; the sum of squares in column MIX of the partial."""
        t = tl.program_id(0).to(tl.int64)
        split = tl.program_id(1)
        i = split * CH + tl.arange(0, CH)
        live = i < D
        k = tl.arange(0, MIXP)
        acc = tl.zeros([MIXP], tl.float32)
        ssq = tl.zeros([CH], tl.float32)
        for s in tl.static_range(M):
            v = tl.load(x_ptr + (t * M + s) * D + i, mask=live, other=0.0).to(tl.float32)
            if WRITE:
                y = tl.load(y_ptr + t * D + i, mask=live, other=0.0).to(tl.float32)
                v = (v + tl.load(post_ptr + t * M + s) * y).to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + (t * M + s) * D + i, v, mask=live)
                v = v.to(tl.float32)
            w = tl.load(fn_ptr + k[:, None] * (M * D) + s * D + i[None, :],
                        mask=(k < MIX)[:, None] & live[None, :], other=0.0)
            acc += tl.sum(w * v[None, :], axis=1)
            ssq += v * v
        acc = tl.where(k == MIX, tl.sum(ssq, 0), acc)
        tl.store(part_ptr + (t * NSPLIT + split) * MIXP + k, acc)

    @triton.jit
    def _mix_rows_kernel(
        x_ptr, y_ptr, post_ptr, out_ptr, fn_ptr, part_ptr, T,
        D: tl.constexpr, M: tl.constexpr, MIX: tl.constexpr, MIXP: tl.constexpr, KP: tl.constexpr,
        CH: tl.constexpr, NSPLIT: tl.constexpr, WRITE: tl.constexpr, BR: tl.constexpr,
    ):
        """`_mix_kernel` for BR rows a program, so each slice of ``fn`` is read once for all of them (a prefill's
        rows would otherwise read it once each); the mix as an fp32 dot, KP its mix width padded to the dot's 16."""
        rows = tl.program_id(0) * BR + tl.arange(0, BR)
        rows64 = rows.to(tl.int64)
        live_r = rows < T
        split = tl.program_id(1)
        i = split * CH + tl.arange(0, CH)
        live = i < D
        k = tl.arange(0, KP)
        both = live_r[:, None] & live[None, :]
        acc = tl.zeros([BR, KP], tl.float32)
        ssq = tl.zeros([BR], tl.float32)
        for s in tl.static_range(M):
            at = (rows64[:, None] * M + s) * D + i[None, :]
            v = tl.load(x_ptr + at, mask=both, other=0.0).to(tl.float32)
            if WRITE:
                y = tl.load(y_ptr + rows64[:, None] * D + i[None, :], mask=both, other=0.0).to(tl.float32)
                g = tl.load(post_ptr + rows64 * M + s, mask=live_r, other=0.0)
                v = (v + g[:, None] * y).to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + at, v, mask=both)
                v = v.to(tl.float32)
            w = tl.load(fn_ptr + k[:, None] * (M * D) + s * D + i[None, :], mask=(k < MIX)[:, None] & live[None, :],
                        other=0.0)
            acc += tl.dot(v, tl.trans(w), input_precision="ieee")
            ssq += tl.sum(v * v, 1)
        acc = tl.where(k[None, :] == MIX, ssq[:, None], acc)
        tl.store(part_ptr + (rows64[:, None] * NSPLIT + split) * MIXP + k[None, :], acc,
                 mask=live_r[:, None] & (k < MIXP)[None, :])

    @triton.jit
    def _read_kernel(
        x_ptr, part_ptr, scale_ptr, base_ptr, norm_ptr, post_ptr, out_ptr,
        rms_eps, hc_eps, norm_eps, magnitude,
        D: tl.constexpr, M: tl.constexpr, MIX: tl.constexpr, MIXP: tl.constexpr, NSPLIT: tl.constexpr,
        NSPLITP: tl.constexpr, BD: tl.constexpr, HEAD: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, MIXP)
        n = tl.arange(0, NSPLITP)
        mix = tl.sum(tl.load(part_ptr + (t * NSPLIT + n[:, None]) * MIXP + k[None, :], mask=(n < NSPLIT)[:, None],
                             other=0.0), axis=0)
        ssq = tl.sum(tl.where(k == MIX, mix, 0.0), 0)
        mix = mix * tl.rsqrt(ssq / (M * D) + rms_eps)
        is_pre = k < M
        base = tl.load(base_ptr + k, mask=k < MIX, other=0.0)
        pre_scale = tl.load(scale_ptr)
        gains = tl.sigmoid(mix * pre_scale + base) + hc_eps
        if not HEAD:
            post_scale = tl.load(scale_ptr + 1)
            post = magnitude * tl.sigmoid(mix * post_scale + base) + hc_eps
            is_post = (k >= M) & (k < MIX)
            tl.store(post_ptr + t * M + (k - M), post, mask=is_post)
        gains = tl.where(is_pre, gains, 0.0)
        # the block's input in the streams' dtype, then its norm, over the channels in steps of BD
        ss = tl.zeros([BD], tl.float32)
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            live = d < D
            acc = tl.zeros([BD], tl.float32)
            for s in tl.static_range(M):
                g = tl.sum(tl.where(k == s, gains, 0.0), 0)
                acc += g * tl.load(x_ptr + (t * M + s) * D + d, mask=live, other=0.0).to(tl.float32)
            r = acc.to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + t * D + d, r, mask=live)
            r = r.to(tl.float32)
            ss += r * r
        rr = tl.rsqrt(tl.sum(ss, 0) / D + norm_eps)
        tl.debug_barrier()
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            live = d < D
            r = tl.load(out_ptr + t * D + d, mask=live, other=0.0).to(tl.float32)
            w = tl.load(norm_ptr + d, mask=live, other=0.0).to(tl.float32)
            tl.store(out_ptr + t * D + d, (r * rr * w).to(out_ptr.dtype.element_ty), mask=live)


def hc_read(
    streams: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_weight: torch.Tensor, *,
    rms_eps: float, hc_eps: float, norm_eps: float, magnitude: float | None = None,
    write: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """One site's read of ``streams (T, m, D)`` and the norm after it: ``(streams, post (T, m) fp32, x (T, D))``,
    ``post`` None for a head read (``magnitude`` None). ``fn`` is ``(2m, m D)`` fp32 at a site, ``(m, m D)`` at the
    head; ``write=(post, y)`` writes ``y (T, D)`` back first, and the streams returned are the written ones."""
    T, M, D = streams.shape
    mix = fn.shape[0]
    head = magnitude is None
    if mix != (M if head else 2 * M) or fn.shape[1] != M * D:
        raise ValueError(f"hc_read: fn {tuple(fn.shape)} for {M} streams of {D}, a {'head' if head else 'site'}")
    streams = streams.contiguous()
    out_streams = streams
    if write is not None:
        out_streams = torch.empty_like(streams)
    post = None if head else torch.empty(T, M, dtype=torch.float32, device=streams.device)
    x = torch.empty(T, D, dtype=streams.dtype, device=streams.device)
    if T == 0:
        return out_streams, post, x
    mixp = triton.next_power_of_2(mix + 1)  # and the sum of squares
    nsplit = triton.cdiv(D, _CH)
    part = torch.empty(T, nsplit, mixp, dtype=torch.float32, device=streams.device)
    w_post, y = (write[0].contiguous(), write[1].contiguous()) if write is not None else (streams, streams)
    if T >= _ROWS_FROM:
        # a prefill's rows by blocks, each slice of ``fn`` read once a block
        _mix_rows_kernel[(triton.cdiv(T, _BR), nsplit)](
            streams, y, w_post, out_streams, fn, part, T, D=D, M=M, MIX=mix, MIXP=mixp, KP=max(16, mixp), CH=_CH,
            NSPLIT=nsplit, WRITE=write is not None, BR=_BR, num_warps=4)
    else:
        _mix_kernel[(T, nsplit)](streams, y, w_post, out_streams, fn, part, D=D, M=M, MIX=mix, MIXP=mixp, CH=_CH,
                                 NSPLIT=nsplit, WRITE=write is not None, num_warps=4)
    _read_kernel[(T,)](out_streams, part, scale, base, norm_weight, post if post is not None else part, x,
                       float(rms_eps), float(hc_eps), float(norm_eps), float(magnitude or 0.0),
                       D=D, M=M, MIX=mix, MIXP=mixp, NSPLIT=nsplit, NSPLITP=triton.next_power_of_2(nsplit),
                       BD=min(_BD, triton.next_power_of_2(D)), HEAD=head, num_warps=8)
    return out_streams, post, x
