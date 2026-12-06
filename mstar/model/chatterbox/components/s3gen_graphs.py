"""CUDA-graph replay of S3Gen's stages: the flow solve, the flow encoder and the vocoder.

The flow-matching estimator is 56 small transformer blocks of width 256 over
a few hundred mel frames. One Euler step launches several hundred kernels of
a few microseconds each, so a solve (10 steps, guidance doubling the rows)
is bound by kernel launches rather than by arithmetic, whatever the batch;
the conformer encoder in front of it and the HiFT vocoder behind it have the
same profile at chunk sizes. Capturing each stage as one CUDA graph per
input shape and replaying it removes that overhead.

``ShapeGraphs`` holds the mechanics: static input buffers per shape, capture
on first use (or ahead of time), least-recently-used eviction past
``max_graphs``, one memory pool shared by every graph (they never run
concurrently and every static input and output stays allocated, so no replay
can write into another graph's memory), and an eager fallback off the GPU
or after a failed capture. The subclasses decide the shape key: the solve
pads request rows to a captured row count, the encoder pads rows and tokens
to a bucket, the vocoder pads one request's frames to a bucket.
"""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch

from mstar.engine.accelerator_graph_backend import (
    CapturedGraph,
)
from mstar.engine.accelerator_graph_runner import capture_into_graph
from mstar.utils.device import DeviceCapability

logger = logging.getLogger(__name__)

Tensors = dict[str, torch.Tensor]
Output = torch.Tensor | tuple[torch.Tensor, ...]


@dataclass
class _CapturedGraph:
    graph: CapturedGraph  # torch.cuda.CUDAGraph (or a stand-in with ``replay``)
    inputs: Tensors  # static buffers the graph reads
    output: Output  # static tensors the graph writes


def _clone(output: Output) -> Output:
    if isinstance(output, tuple):
        return tuple(t.clone() for t in output)
    return output.clone()


class ShapeGraphs:
    """Replays ``fn(tensors, extra)`` from a captured CUDA graph per input shape.

    ``fn`` takes a dict of same-device tensors plus a tuple of hashable
    extras (step counts, flags) and returns a tensor or a tuple of tensors; it
    must not draw random numbers or synchronise. Subclasses may pad the
    tensors to a captured shape (``pad``) and cut the result back (``trim``).
    """

    def __init__(self, fn: Callable[[Tensors, tuple], Output], *, max_graphs: int = 64, capture_after: int = 1):
        self._fn = fn
        self.max_graphs = int(max_graphs)
        # a shape is captured on its ``capture_after``-th use: 1 captures at
        # once, 2 leaves shapes that never recur (an utterance's last chunk
        # has its own length) to the eager path instead of paying a capture
        # for a graph nobody replays
        self.capture_after = max(1, int(capture_after))
        # False once every shape was captured ahead of time: a shape left out then runs eagerly
        self.lazy = True
        self._seen: dict[tuple, int] = {}
        self._graphs: OrderedDict[tuple, _CapturedGraph] = OrderedDict()
        self._graph_pool = None
        self._device: torch.device | None = None  # the graphs', once one is captured
        self.captures = 0
        self.replays = 0
        self.disabled = False

    def __len__(self) -> int:
        return len(self._graphs)

    def keys(self) -> list[tuple]:
        return list(self._graphs)

    # -- shape policy (subclasses) ------------------------------------------

    def pad(self, tensors: Tensors, extra: tuple) -> Tensors | None:
        """The tensors brought to a captured shape, or None to run eagerly."""
        return tensors

    def trim(self, output: Output, tensors: Tensors) -> Output:
        """The result cut back to the caller's shape."""
        return output

    @staticmethod
    def key_of(tensors: Tensors, extra: tuple) -> tuple:
        return (tuple((name, tuple(t.shape)) for name, t in tensors.items()), extra)

    # -- replay ------------------------------------------------------------

    @torch.no_grad()
    def run(self, tensors: Tensors, extra: tuple = ()) -> Output:
        if self.disabled or not self._capturable(tensors):
            return self._fn(tensors, extra)
        padded = self.pad(tensors, extra)
        if padded is None:
            return self._fn(tensors, extra)
        key = self.key_of(padded, extra)
        entry = self._graphs.get(key)
        if entry is None:
            if not self.lazy:
                return self._fn(tensors, extra)
            if self.capture_after > 1:
                seen = self._seen.get(key, 0) + 1
                self._seen[key] = seen
                if seen < self.capture_after:
                    return self._fn(tensors, extra)
                del self._seen[key]
            try:
                entry = self._capture(key, padded, extra)
            except Exception:
                logger.warning("%s: capturing shape %s failed; running eagerly from now on",
                               type(self).__name__, key, exc_info=True)
                self._give_up()
                return self._fn(tensors, extra)
        else:
            self._graphs.move_to_end(key)
            self._load(entry, padded)
        entry.graph.replay()
        self.replays += 1
        # trimmed first: a short call on a long bucket copies only its own part
        return _clone(self.trim(entry.output, tensors))

    # -- internals -----------------------------------------------------------

    def _give_up(self) -> None:
        """Every call runs eagerly from now on, so the graphs captured so far,
        which would never replay, give back their memory, once any replay
        still reading their buffers is done."""
        self.disabled = True
        if self._graphs and self._device is not None:
            torch.accelerator.synchronize(self._device)
        self._graphs.clear()
        self._graph_pool = None

    @staticmethod
    def _capturable(tensors: Tensors) -> bool:
        return DeviceCapability.of(next(iter(tensors.values())).device).graph_backend is not None

    @staticmethod
    def _load(entry: _CapturedGraph, tensors: Tensors) -> None:
        for name, value in tensors.items():
            entry.inputs[name].copy_(value)

    def _capture(self, key: tuple, tensors: Tensors, extra: tuple) -> _CapturedGraph:
        while len(self._graphs) >= self.max_graphs:
            self._graphs.popitem(last=False)
        static = {name: value.clone() for name, value in tensors.items()}

        def run() -> Output:
            return self._fn(static, extra)

        graph, output = self._record(run, next(iter(static.values())).device)
        entry = _CapturedGraph(graph=graph, inputs=static, output=output)
        self._graphs[key] = entry
        self.captures += 1
        return entry

    def _record(self, run: Callable[[], Output], device: torch.device):
        """Warm ``run`` up on a side stream (cuBLAS/cuDNN pick their kernels;
        twice before the very first capture), then capture it into the shared
        pool with the engine's capture helper, which undoes a failed capture's
        allocator and stream state."""
        backend = DeviceCapability.of(device).graph_backend
        index = device.index if device.index is not None else torch.accelerator.current_device_index()
        self._device = torch.device(device.type, index)
        with torch.accelerator.device_index(index):
            if self._graph_pool is None:
                self._graph_pool = backend.graph_pool_handle()
            stream = backend.new_stream()
            stream.wait_stream(backend.current_stream())
            with backend.stream_context(stream):
                for _ in range(2 if self.captures == 0 else 1):
                    run()
            backend.current_stream().wait_stream(stream)
            backend.synchronize()
            return capture_into_graph(run, self._graph_pool, device, autocast_dtype=None)


def _rows_for(rows: Sequence[int], batch: int) -> int | None:
    for r in rows:
        if r >= batch:
            return r
    return None


def _pad_rows(tensors: Tensors, rows: int) -> Tensors:
    """Zero rows appended so every tensor has ``rows`` on its first dim."""
    out = {}
    for name, value in tensors.items():
        if value.shape[0] == rows:
            out[name] = value
        else:
            padded = value.new_zeros((rows, *value.shape[1:]))
            padded[: value.shape[0]] = value
            out[name] = padded
    return out


class SolveGraphs(ShapeGraphs):
    """One graph per ``(rows, frames, steps)`` for the whole flow solve.

    ``solve`` takes ``(mu, mask, spks, cond, noise, n_timesteps)`` (batch first,
    mel frames last) and returns the solved mel. Frames are already padded to
    a bucket by ``S3Gen.tokens_to_mel_rows``; request rows are padded here to
    the next captured row count (zero rows behind a zero mask, cut off the
    result). A batch beyond the largest row count runs eagerly.
    """

    INPUTS = ("mu", "mask", "spks", "cond", "noise")

    def __init__(self, solve: Callable[..., torch.Tensor], *, rows: Sequence[int] = (1, 2, 4, 8), max_graphs: int = 64):
        if not rows or min(rows) < 1:
            raise ValueError("rows must be positive row counts")
        self.rows = tuple(sorted(set(int(r) for r in rows)))

        def fn(tensors: Tensors, extra: tuple) -> torch.Tensor:
            return solve(*(tensors[name] for name in self.INPUTS), extra[0])

        super().__init__(fn, max_graphs=max_graphs)

    def rows_for(self, batch: int) -> int | None:
        """The captured row count a ``batch``-row solve is padded to, or None."""
        return _rows_for(self.rows, batch)

    @staticmethod
    def key_of(tensors: Tensors, extra: tuple) -> tuple:
        """``(rows, frames, steps)``: the channel dims are fixed by the model."""
        return (tensors["mu"].shape[0], tensors["mu"].shape[-1], extra[0])

    def pad(self, tensors: Tensors, extra: tuple) -> Tensors | None:
        rows = self.rows_for(tensors["mu"].shape[0])
        return None if rows is None else _pad_rows(tensors, rows)

    def trim(self, output: Output, tensors: Tensors) -> Output:
        return output[: tensors["mu"].shape[0]]

    def __call__(
        self, mu: torch.Tensor, mask: torch.Tensor, spks: torch.Tensor, cond: torch.Tensor,
        noise: torch.Tensor, n_timesteps: int,
    ) -> torch.Tensor:
        tensors = dict(zip(self.INPUTS, (mu, mask, spks, cond, noise), strict=True))
        return self.run(tensors, (int(n_timesteps),))

    @torch.no_grad()
    def warmup(self, frames: Iterable[int], n_timesteps: int, example: Tensors) -> int:
        """Capture every ``(rows, frames)`` shape ahead of time from ``example``
        inputs (one row each, frames ≥ every requested length; the head is used).
        Returns how many graphs were captured. Inference only, like ``run``:
        with autograd on, the warm-up solves would keep every activation of
        the 560 estimator blocks alive (tens of GB for a few rows)."""
        before = self.captures
        if not self._capturable(example):
            return 0
        for f in sorted(set(int(x) for x in frames)):
            for rows in self.rows:
                if self.disabled:
                    break
                one = {name: (t[:1] if name == "spks" else t[:1, :, :f]) for name, t in example.items()}
                padded = _pad_rows(one, rows)
                key = self.key_of(padded, (int(n_timesteps),))
                if key in self._graphs:
                    continue
                try:
                    self._capture(key, padded, (int(n_timesteps),))
                except Exception:
                    logger.warning("SolveGraphs: capturing shape %s failed; graphs stay off", key, exc_info=True)
                    self.disabled = True
        return self.captures - before


class EncoderGraphs(ShapeGraphs):
    """One graph per ``(rows, tokens)`` bucket for the flow token encoder.

    Rows are padded to a captured row count and the token axis to a multiple
    of ``token_bucket`` (the frame bucket over the token-to-mel ratio, so the
    frames the encoder returns are already bucketed). Padding rows carry
    length 0 and padding tokens fall behind each row's length; the encoder
    zeroes and masks them, so valid rows and positions are unaffected.
    """

    def __init__(
        self, encoder: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]], *,
        rows: Sequence[int] = (1, 2, 4, 8), token_bucket: int = 32, max_graphs: int = 64,
    ):
        if token_bucket < 1:
            raise ValueError("token_bucket must be at least 1")
        self.rows = tuple(sorted(set(int(r) for r in rows)))
        self.token_bucket = int(token_bucket)

        def fn(tensors: Tensors, extra: tuple) -> tuple[torch.Tensor, torch.Tensor]:
            return tuple(encoder(tensors["tokens"], tensors["lens"]))

        super().__init__(fn, max_graphs=max_graphs)

    def pad(self, tensors: Tensors, extra: tuple) -> Tensors | None:
        tokens, lens = tensors["tokens"], tensors["lens"]
        rows = _rows_for(self.rows, tokens.shape[0])
        if rows is None:
            return None
        length = -(-tokens.shape[1] // self.token_bucket) * self.token_bucket
        padded_tokens = tokens.new_zeros((rows, length))
        padded_tokens[: tokens.shape[0], : tokens.shape[1]] = tokens
        padded_lens = lens.new_zeros((rows,))
        padded_lens[: lens.shape[0]] = lens
        return {"tokens": padded_tokens, "lens": padded_lens}

    def trim(self, output: Output, tensors: Tensors) -> Output:
        batch = tensors["tokens"].shape[0]
        return tuple(t[:batch] for t in output)

    def __call__(self, tokens: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.run({"tokens": tokens, "lens": lens})


def vocoder_frame_step(step: int) -> int:
    """``step`` as the vocoder's frame bucket (``s3gen_vocoder_frame_bucket``):
    0 for exact lengths, else a power of two."""
    if step < 0 or step & (step - 1):
        raise ValueError(f"the vocoder's frame bucket {step} must be 0 (exact lengths) or a power of two")
    return int(step)


def vocoder_bucket(frames: int, step: int) -> int:
    """The padded frame count a ``frames``-frame vocoder call replays at: the
    next multiple of ``step``."""
    return -(-frames // step) * step


class VocoderGraphs(ShapeGraphs):
    """One graph per ``(frame bucket, with cache)`` for the HiFT vocoder up to
    its output spectrum (``HiFTGenerator.spectrum``); the inverse STFT runs
    eagerly behind the replay because ``torch.istft`` synchronises.

    The vocoder runs one request at a time behind its own excitation cache.
    The mel and the excitation noise are zero-padded to the frame bucket
    (``vocoder_bucket``) and the valid frame count goes in as a tensor, which
    ``spectrum`` masks every conv past, so the trimmed result is the
    exact-length one (to float rounding) and an utterance's last chunk, whose
    length is its own, replays a graph instead of running eagerly. Eagerly
    each new conv shape is a search for its algorithms (MIOpen's find, on
    ROCm) and launches hundreds of small kernels. A call past ``max_frames``
    runs eagerly at its own length: past the longest streamed chunk that is a
    long unstreamed utterance, whose length rarely recurs and whose graph
    would hold buffers its size for good. So the buckets are known up front,
    and ``warmup`` captures them all at load; a call to a bucket it didn't
    capture (or whose capture failed, ``failed``) runs eagerly, as nothing is
    captured once ``warmup`` has run. Calls carry a cache ``cache_samples``
    long (a streamed chunk after the first) or none, so each bucket is
    captured with and without one, or without only when ``cache_samples`` is
    0. ``frame_bucket=0`` keys on the exact frame count instead, capturing a
    length on its second use, and ``max_frames=None`` sets no cap on it. The
    excitation noise is drawn outside (see ``HiFTGenerator.draw_noise``) and
    comes in as a tensor input.
    """

    def __init__(
        self, spectrum: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]], *,
        samples_per_frame: int, hop: int, frame_bucket: int = 0, max_frames: int | None = None,
        cache_samples: int = 0, uncached_max_frames: int | None = None, max_graphs: int = 128,
    ):
        self.frame_bucket = vocoder_frame_step(frame_bucket)
        if self.frame_bucket and max_frames is None:
            raise ValueError("a vocoder frame bucket needs a cap on the frames (max_frames)")
        self.max_frames = math.inf if max_frames is None else int(max_frames)
        self.uncached_max_frames = (
            self.max_frames if uncached_max_frames is None else min(int(uncached_max_frames), self.max_frames)
        )
        self.samples_per_frame = int(samples_per_frame)
        self.hop = int(hop)
        self.cache_samples = int(cache_samples)
        # the (bucket, with a cache) shapes ``warmup`` failed to capture, which run eagerly
        self.failed: list[tuple[int, bool]] = []
        if len(self.variants()) > max_graphs:
            raise ValueError(
                f"a vocoder frame bucket of {self.frame_bucket} makes {len(self.variants())} graphs up to "
                f"{self.max_frames} frames, past the {max_graphs} kept: take a larger bucket"
            )

        def fn(tensors: Tensors, extra: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return tuple(spectrum(
                tensors["mel"], tensors["phase"], tensors["harmonic"], tensors.get("cache"), tensors.get("frames"),
            ))

        # exact lengths: a length is captured on its second use, so the ramp's
        # chunk lengths, which recur across requests, soon replay; a final
        # chunk's runs eagerly until it recurs. Each is captured while serving
        # and held, up to ``max_graphs`` (HiFT's allocate 33-44 MiB each on an
        # H200, 50 to 412 frames), where the engine's capture plan never sees
        # them. Buckets recur, so they are captured on first use, or all of
        # them by ``warmup``.
        super().__init__(fn, max_graphs=max_graphs, capture_after=1 if self.frame_bucket else 2)

    def buckets(self) -> list[int]:
        """The padded frame counts of every call up to ``max_frames``."""
        if not self.frame_bucket:
            return []
        return list(range(self.frame_bucket, vocoder_bucket(self.max_frames, self.frame_bucket) + 1, self.frame_bucket))

    def variants(self) -> list[tuple[int, bool]]:
        """The ``(bucket, with a cache)`` graphs ``warmup`` captures: every
        bucket with a cache ``cache_samples`` long (none when it is 0), and
        without one those up to ``uncached_max_frames``."""
        if not self.frame_bucket:
            return []
        uncached = vocoder_bucket(self.uncached_max_frames, self.frame_bucket)
        return [(bucket, False) for bucket in self.buckets() if bucket <= uncached] + (
            [(bucket, True) for bucket in self.buckets()] if self.cache_samples else []
        )

    @torch.no_grad()
    def warmup(self, example: Tensors) -> int:
        """Capture every graph of ``variants`` from ``example`` inputs as
        ``__call__`` takes them (one row; ``mel``, ``phase`` and ``harmonic``
        at least ``max_frames`` long), and capture nothing after: a call
        outside them runs eagerly. A graph that fails to capture is logged and
        kept in ``failed``; the others are still captured. At load, so the
        graphs' memory is taken before the engine's capture plan reads what is
        free. Returns how many graphs were captured. Exact lengths aren't
        known up front: with ``frame_bucket=0`` this does nothing, and lengths
        keep being captured on their second use."""
        if not self.frame_bucket or self.disabled:
            return 0
        before = self.captures
        if self._capturable(example):
            mel = example["mel"]
            cache = mel.new_zeros(1, 1, self.cache_samples)
            for bucket, cached in self.variants():
                # a call this long pads to the bucket: the last bucket's top is past the cap
                frames = min(bucket, self.max_frames)
                tensors = {
                    "mel": mel[..., :frames], "phase": example["phase"],
                    "harmonic": example["harmonic"][..., : frames * self.samples_per_frame],
                }
                if cached:
                    tensors["cache"] = cache
                padded = self.pad(tensors, ())
                key = self.key_of(padded, ())
                if key in self._graphs:
                    continue
                try:
                    self._capture(key, padded, ())
                except Exception:
                    logger.warning(
                        "VocoderGraphs: capturing the %d-frame bucket %s a cache failed; it runs eagerly",
                        bucket, "with" if cached else "without", exc_info=True,
                    )
                    self.failed.append((bucket, cached))
        self.lazy = False
        return self.captures - before

    def pad(self, tensors: Tensors, extra: tuple) -> Tensors | None:
        mel = tensors["mel"]
        frames = mel.shape[-1]
        if frames > self.max_frames:
            return None
        if not self.frame_bucket:
            return tensors
        extra_frames = vocoder_bucket(frames, self.frame_bucket) - frames
        return {
            **tensors,
            "mel": torch.nn.functional.pad(mel, (0, extra_frames)),
            "harmonic": torch.nn.functional.pad(tensors["harmonic"], (0, extra_frames * self.samples_per_frame)),
            "frames": torch.full((mel.shape[0],), frames, dtype=torch.long, device=mel.device),
        }

    def trim(self, output: Output, tensors: Tensors) -> Output:
        if not self.frame_bucket:
            return output
        frames = tensors["mel"].shape[-1]
        magnitude, phase, source = output
        spectrum_frames = frames * self.samples_per_frame // self.hop + 1
        return (
            magnitude[..., :spectrum_frames], phase[..., :spectrum_frames],
            source[..., : frames * self.samples_per_frame],
        )

    def __call__(
        self, mel: torch.Tensor, phase: torch.Tensor, harmonic: torch.Tensor, cache: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tensors = {"mel": mel, "phase": phase, "harmonic": harmonic}
        if cache is not None and cache.shape[-1] > 0:
            tensors["cache"] = cache
        return self.run(tensors)
