"""``fp8_linear``: the block-fp8 dense linear's kernel (``mstar.utils.dense_fp8``) per token count.

Each bucket times one linear, its activation quantization and SwiGLU included, inside a CUDA graph
of one call per weight copy. The copies together outgrow the L2, so every call reads its weight
from HBM, as in a decode step. The w8a16 kernel's tiles are timed first at one pipeline depth and
warp count, then the fastest ones at every other, and the fastest FINALISTS choices of all
implementations again for longer, since the best of many short timings is partly luck.

A candidate, and the row that runs now, competes only when its output is within its
implementation's tolerance of the fp32 product with the dequantized weight. The weight's block
scales vary 16-fold, so a GEMM that reads them in another layout fails that check.
"""
from __future__ import annotations

import importlib.metadata
import itertools
import math
from collections.abc import Iterator, Mapping

import torch

from benchmark.kernels.sweep import BucketResult
from benchmark.kernels.timing import time_graph
from mstar.kernels import Choice, TableEntry
from mstar.utils import dense_fp8
from mstar.utils.dense_fp8 import FP8_LINEAR
from mstar.utils.fp8_block import dequantize_fp8_block_weight, quantize_fp8_block_weight

DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
BLOCK = (128, 128)
COLD_BYTES = 512 << 20  # of weight copies
FMA_MAX_TOKENS = 4  # the FMA tile keeps an accumulator per token
FINALISTS = 6
REFINED = 4  # tiles timed at every pipeline depth and warp count
CHECKED_ROWS = 64  # of each end of a large output


def candidates(m: int, n: int, k: int, glu: bool) -> Iterator[dict]:
    """w8a16 tiles the kernel takes at ``m`` tokens, at one pipeline depth and warp count."""
    fma = ((False, bn, bk, split, None) for bn, bk, split in itertools.product((8, 16), (128, 256, 512), (1, 2, 4, 8)))
    dot = ((True, bn, bk, split, tb) for bn, bk, split, tb in
           itertools.product((16, 32, 64, 128), (128, 256), (1, 2, 4, 8, 16), (16, 32, 64)))
    for is_dot, bn, bk, split, tb in itertools.chain(fma if m <= FMA_MAX_TOKENS else (), dot if m > 2 else ()):
        if k % (split * bk) or (glu and n % bn) or (tb or 0) >= max(32, 4 * m):
            continue
        if split > 1 and -(-n // bn) * -(-m // (tb or FMA_MAX_TOKENS)) > dense_fp8._MAX_TILES:
            continue  # the kernel would drop the split
        yield {"DOT": is_dot, "BN": bn, "BK": bk, "SPLIT": split, "STAGES": 3, "num_warps": 4,
               **({"TB": tb} if tb else {})}


def refinements(cfg: Mapping, quick: bool = False) -> Iterator[dict]:
    for stages, warps in itertools.product((2, 3) if quick else (2, 3, 4, 5), (2, 4) if quick else (2, 4, 8)):
        if (stages, warps) != (cfg["STAGES"], cfg["num_warps"]):
            yield {**cfg, "STAGES": stages, "num_warps": warps}


class Fp8LinearSweep:
    op = "fp8_linear"
    default_buckets = DEFAULT_BUCKETS

    def __init__(self, shape: Mapping[str, int], dtype: torch.dtype, device: torch.device, quick: bool = False):
        self.N, self.K, self.glu = shape["N"], shape["K"], bool(shape["glu"])
        self.device, self.quick = device, quick
        self.unavailable = FP8_LINEAR.unavailable(FP8_LINEAR.target(dtype, shape, device))
        try:
            self.provenance = {"flashinfer": importlib.metadata.version("flashinfer-python")}
        except importlib.metadata.PackageNotFoundError:
            self.provenance = {}
        torch.manual_seed(0)
        rows = self.N * (1 + self.glu)
        factor = torch.exp2(4 * torch.rand(-(-rows // BLOCK[0]), -(-self.K // BLOCK[1]), device=device) - 2)
        factor = factor.repeat_interleave(BLOCK[0], 0)[:rows].repeat_interleave(BLOCK[1], 1)[:, :self.K]
        q, s = quantize_fp8_block_weight(torch.randn(rows, self.K, device=device) * 0.02 * factor, BLOCK)
        self.dense = dequantize_fp8_block_weight(q, s, BLOCK, torch.float32)
        self.weights = [(q.clone(), s.clone()) for _ in range(max(2, -(-COLD_BYTES // q.numel())))]

    def builtin(self, m: int) -> Choice:
        """The built-in rule's choice at ``m`` tokens, a w8a16 one with its tile spelled out."""
        impl = dense_fp8._builtin(self.device, self.N, self.K, self.glu, m)
        if impl != "w8a16":
            return Choice(impl)
        tile = dense_fp8._w8a16_tiles(m, self.N, self.K, self.glu)
        if tile["DOT"]:
            tile.setdefault("TB", dense_fp8._token_tile(m))
        return Choice(impl, tile)

    def check(self, entry: TableEntry) -> None:
        refused = sorted(set(entry.impls()) & set(self.unavailable))
        if refused:
            raise ValueError(f"rows name {refused}, which can't run here: {self.unavailable}")
        for key, choice in entry.rows:
            if choice.config is not None and not choice.config["DOT"] and (key is None or key > FMA_MAX_TOKENS):
                raise ValueError(f"the row to {key or 'any'} tokens is an FMA tile, which takes {FMA_MAX_TOKENS}; "
                                 "sweep larger counts (--buckets)")

    def run_bucket(self, m: int, current: Choice | None) -> BucketResult:
        """``current`` is the table's row for ``m``; None, the built-in rule's choice."""
        default = self.builtin(m)
        current = default if current is None else current
        x = torch.randn(m, self.K, device=self.device).bfloat16()
        # past a few hundred tokens a call reads its weight many times: fewer copies time the same
        weights = self.weights if m <= 128 else self.weights[:max(2, len(self.weights) // 8)]
        ends = slice(None) if m <= 2 * CHECKED_ROWS else torch.cat(
            [torch.arange(CHECKED_ROWS), torch.arange(m - CHECKED_ROWS, m)]).to(self.device)
        ref = x[ends].float() @ self.dense.T
        if self.glu:
            gate, up = ref.chunk(2, dim=1)
            ref = torch.nn.functional.silu(gate) * up

        def launch(choice: Choice, w, s):
            return dense_fp8._launch(choice.impl, choice.config, x, w, s, BLOCK, self.glu)

        def passes(choice: Choice) -> bool:
            try:
                out = launch(choice, *self.weights[0])[ends]
                return FP8_LINEAR.impl(choice.impl).tolerance.error(out, ref) <= 1.0
            except Exception:  # noqa: BLE001 - a tile Triton or the kernel's asserts reject
                return False

        def us_of(choice: Choice, replays: int) -> float:
            return time_graph(lambda: [launch(choice, w, s) for w, s in weights], replays, warmup=1) / len(weights)

        timed: list[tuple[float, Choice]] = []
        rejected = 0

        def consider(choice: Choice) -> None:
            nonlocal rejected
            if passes(choice):
                timed.append((us_of(choice, 5), choice))
            else:
                rejected += 1

        for cfg in candidates(m, self.N, self.K, self.glu):
            consider(Choice("w8a16", cfg))
        for _, tile in sorted(timed, key=lambda t: t[0])[:REFINED]:
            for cfg in refinements(tile.config, self.quick):
                consider(Choice("w8a16", cfg))
        for impl in FP8_LINEAR.impls:
            if impl.name != "w8a16" and impl.name not in self.unavailable:
                consider(Choice(impl.name))
        timed.sort(key=lambda t: t[0])
        impl_us = {}
        for us, choice in timed:
            impl_us.setdefault(choice.impl, us)
        finals = [(us_of(choice, 20), choice) for _, choice in timed[:FINALISTS]]
        best_us, best = min(finals, key=lambda t: t[0], default=(math.nan, None))
        return BucketResult(
            bucket=m, current=current, current_us=us_of(current, 20) if passes(current) else math.nan,
            default_us=us_of(default, 20) if passes(default) else math.nan, best=best, best_us=best_us,
            impl_us=impl_us, timed=len(timed), rejected=rejected)
