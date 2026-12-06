"""Sampled-frame video decode, split across the clip's keyframe intervals.

Decoding a frame means decoding every frame from the keyframe before it, so a
sample spread over a whole clip costs a decode of most of the clip on one
decoder. Each keyframe interval (GOP) decodes independently, so the sampled
frames are grouped by GOP and the groups decoded on separate decoders in
threads (FFmpeg releases the GIL). Every frame is decoded from the same
keyframe as on one decoder, so the frames are bit-identical.

Where torchcodec can't decode (``media_limits.ffmpeg_unavailable``: ROCm, or no
FFmpeg shared libraries), :func:`pyav_frames` and :func:`pyav_metadata` decode
with PyAV instead, which bundles its own FFmpeg: the same frames, numbered and
described as torchcodec's exact mode numbers and describes them.
"""
from __future__ import annotations

import bisect
import functools
import io
import logging
import threading
from collections.abc import Callable, Sequence

import torch

from mstar.model import media_limits
from mstar.model.media_limits import VideoBudget, video_decode_threads
from mstar.utils import cpus
from mstar.utils.threads import ThreadPool

logger = logging.getLogger(__name__)


@functools.cache
def _max_decoders() -> int:
    """The shared decode pool's size, so also the most groups one request's
    frames split into. Each decoder runs ``video_decode_threads()`` FFmpeg
    threads, so the pool fits the CPUs the process's plan leaves unpinned; and
    at most 6, as a larger pool measured within noise on V-JEPA2's benchmark."""
    return max(1, min(6, cpus.plan().left // video_decode_threads()))


_pool: ThreadPool | None = None
_pool_lock = threading.Lock()


def _decode_pool() -> ThreadPool:
    """One pool for the process's concurrent preprocesses, so they share the decoder cap."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPool(_max_decoders(), thread_name_prefix="video_decode")
        return _pool


@functools.cache
def _warn_no_key_frames() -> None:
    # called while the first failure is handled, so exc_info logs its cause
    logger.warning(
        "could not read a video's keyframe index from torchcodec, so its sampled frames decode on "
        "one decoder, not split by keyframe interval (warned once; each failure is logged at debug level)",
        exc_info=True,
    )


Transform = Callable[[torch.Tensor], torch.Tensor]


def _identity(frames: torch.Tensor) -> torch.Tensor:
    return frames


def _decode(source, indices: list[int], transform: Transform, decoder=None) -> torch.Tensor:
    if decoder is None:
        from torchcodec.decoders import VideoDecoder

        decoder = VideoDecoder(source, num_ffmpeg_threads=video_decode_threads())
    return transform(decoder.get_frames_at(indices=indices).data)


def decode_frames_at(
    source: str | torch.Tensor, indices: list[int], transform: Transform | None = None,
) -> torch.Tensor:
    """The frames at ``indices``, in that order: ``[len(indices), C, H, W]``
    uint8, or what ``transform`` makes of them.

    ``source``: the video as torchcodec's ``VideoDecoder`` opens it, a path or
    the file's bytes as a uint8 tensor; every decoder reads the bytes without
    the file. ``transform``: a frame-by-frame map of a ``[n, C, H, W]`` uint8
    batch (e.g. convert and resize), applied to each group on its decoding
    thread, so it overlaps the other groups' decode.
    """
    if media_limits.ffmpeg_unavailable():
        # one decoder from the start, not split by keyframe interval as below
        # (slower on a long clip, the same frames)
        return (transform or _identity)(pyav_frames(source, indices))
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(source, num_ffmpeg_threads=video_decode_threads())
    keys: list[int] = []
    if _max_decoders() > 1:
        try:
            # private in torchcodec (0.5 to 0.16 at least): any failure means one decoder
            keys = sorted(torch.as_tensor(decoder._get_key_frame_indices()).tolist())
        except Exception:  # noqa: BLE001
            logger.debug("keyframe index unavailable: the sampled frames decode on one decoder", exc_info=True)
            _warn_no_key_frames()
    order = sorted(set(indices))
    by_gop: dict[int, list[int]] = {}
    for i in order:
        by_gop.setdefault(bisect.bisect_right(keys, i), []).append(i)
    gops = list(by_gop.values())
    transform = transform or _identity
    if len(gops) < 2:
        return transform(decoder.get_frames_at(indices=indices).data)
    workers = min(len(gops), _max_decoders())
    # contiguous runs of GOPs, balanced by frame count
    groups: list[list[int]] = [[] for _ in range(workers)]
    target, done = len(order) / workers, 0
    for gop in gops:
        groups[min(int((done + len(gop) / 2) / target), workers - 1)].extend(gop)
        done += len(gop)
    groups = [grp for grp in groups if grp]
    # the first group decodes on the decoder already open, each other group opens its own
    decoders = [decoder] + [None] * (len(groups) - 1)
    decoded = list(_decode_pool().map(lambda grp, dec: _decode(source, grp, transform, dec), groups, decoders))
    where = {i: (frames, r) for grp, frames in zip(groups, decoded, strict=True) for r, i in enumerate(grp)}
    out = torch.empty((len(indices), *decoded[0].shape[1:]), dtype=decoded[0].dtype)
    for k, i in enumerate(indices):
        frames, r = where[i]
        out[k] = frames[r]
    return out


def _pyav_open(source: str | torch.Tensor):
    """``source`` (a path, or the file's bytes as a uint8 tensor) opened by PyAV."""
    if isinstance(source, torch.Tensor):
        source = io.BytesIO(source.numpy().tobytes())
    container = media_limits.pyav().open(source)
    if not container.streams.video:
        container.close()
        raise RuntimeError("no video stream")
    return container


def _upright_rgb(frame) -> torch.Tensor:
    """``[3, H, W]`` uint8 RGB, turned upright by the frame's display matrix
    (counter-clockwise degrees) as torchcodec turns it."""
    image = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
    turns = round((frame.rotation or 0) / 90) % 4
    return torch.rot90(image, turns, dims=(1, 2)) if turns else image


def _pyav_frame_times(source: str | torch.Tensor) -> tuple[list[tuple[int, int]], object]:
    """Each frame's ``(time, duration)`` in the stream's time base, in
    presentation order, and the stream's time base: as torchcodec's exact mode
    indexes frames, one per packet that holds data and isn't marked discard, at
    its pts, or its dts where the demuxer gives none."""
    times = []
    with _pyav_open(source) as container:
        stream = container.streams.video[0]
        for packet in container.demux(stream):
            # PyAV's last packet is empty: it flushes the decoder
            time = packet.pts if packet.pts is not None else packet.dts
            if packet.size == 0 or packet.is_discard or time is None:
                continue
            times.append((time, packet.duration or 0))
        time_base = stream.time_base
    return sorted(times), time_base


def pyav_metadata(source: str | torch.Tensor) -> dict:
    """What torchcodec's exact mode reports for ``source``'s first video stream,
    under its names: ``num_frames``, ``average_fps``, ``duration_seconds``,
    ``begin_stream_seconds``, ``end_stream_seconds``, the upright ``height`` and
    ``width``, and ``rotation``. Like torchcodec, from a pass over the packets
    (:func:`_pyav_frame_times`) rather than the header, which a WebM leaves
    without a frame count; only the first frame decodes, for its display matrix."""
    with _pyav_open(source) as container:
        stream = container.streams.video[0]
        first = next(container.decode(stream), None)
        header_fps = stream.average_rate
        width, height = stream.codec_context.width, stream.codec_context.height
    rotation = float(first.rotation or 0) if first is not None else 0.0
    times, time_base = _pyav_frame_times(source)
    if not times:
        # a raw stream (.h264) has no packet times to number frames by; torchcodec refuses it too
        raise RuntimeError("the video has no frames with timestamps")
    count = len(times)
    begin_s = float(times[0][0] * time_base)
    end_s = float(max(t + d for t, d in times) * time_base)
    duration = end_s - begin_s
    if round(rotation / 90) % 2:
        width, height = height, width
    return {
        "num_frames": count,
        "average_fps": count / duration if duration > 0 else (float(header_fps) if header_fps else None),
        "duration_seconds": duration,
        "begin_stream_seconds": begin_s,
        "end_stream_seconds": end_s,
        "height": height or None,
        "width": width or None,
        "rotation": rotation or None,
    }


def pyav_frames(
    source: str | torch.Tensor, indices: Sequence[int] | None = None, budget: VideoBudget | None = None,
) -> torch.Tensor:
    """The frames at ``indices`` in that order, or every frame that decodes
    when None: ``[n, 3, H, W]`` uint8 RGB, upright. FFmpeg's decoders are
    bit-exact and both libraries convert to RGB with swscale, so these are the
    frames torchcodec decodes on the host. Index ``i`` is the ``i``-th frame
    time :func:`pyav_metadata` counts, and gets the first frame that decodes at
    or after it: the same frame wherever every frame decodes, and the next one
    where some don't (a stream cut before its keyframe). One decoder
    runs from the start to the last index asked for, on
    ``video_decode_threads()`` FFmpeg threads; ``budget`` is charged each frame
    kept as it decodes. An index past the clip's frames, or one no frame
    decodes for, is refused as undecodable (RuntimeError)."""
    if indices is not None and not len(indices):
        meta = pyav_metadata(source)
        return torch.empty((0, 3, meta["height"] or 0, meta["width"] or 0), dtype=torch.uint8)
    pending: list[tuple[int, int]] = []  # (frame time, index), latest first
    if indices is not None:
        times = [t for t, _ in _pyav_frame_times(source)[0]]
        wanted = {int(i) for i in indices}
        if past := [i for i in wanted if not -len(times) <= i < len(times)]:
            raise RuntimeError(f"frame {past[0]} is past the video's {len(times)} frames")
        pending = sorted(((times[i], i) for i in wanted), reverse=True)
    kept: dict[int, torch.Tensor] = {}
    with _pyav_open(source) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = video_decode_threads()
        for n, frame in enumerate(container.decode(stream)):
            if indices is None:
                hits = [n]
            else:
                # a frame with no time (a raw stream) stands at its place in order
                time = frame.pts if frame.pts is not None else times[min(n, len(times) - 1)]
                hits = []
                while pending and pending[-1][0] <= time:
                    hits.append(pending.pop()[1])
            if hits:
                if budget is not None:
                    for _ in hits:
                        budget.add(frame.height, frame.width)
                image = _upright_rgb(frame)
                kept.update(dict.fromkeys(hits, image))
            if indices is not None and not pending:
                break
    if indices is None:
        if not kept:
            raise RuntimeError("no video frames decoded")
        return torch.stack([kept[i] for i in range(len(kept))])
    if pending:
        raise RuntimeError(f"frame {pending[-1][1]} did not decode")
    return torch.stack([kept[int(i)] for i in indices])
