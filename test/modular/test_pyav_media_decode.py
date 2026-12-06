"""Video and compressed audio through PyAV, where torchcodec can't load (ROCm).

The loaders decode with torchcodec when it imports and with PyAV otherwise
(``media_limits.ffmpeg_unavailable``). With torchcodec installed, each clip here
decodes through both, and PyAV must give torchcodec's frames, samples and
metadata:

- video (H.264 in MP4, VP9 and VP8 in WebM, and an MP4 whose display matrix
  turns it 90 degrees): every frame within 2 levels of 255 (both run FFmpeg's
  bit-exact decoders and swscale, and on the clips here they agree exactly), and
  the frame count, frame rate, duration and upright size equal;
- audio (AAC in M4A, Opus in WebM) at 16 kHz mono: samples within 1e-5 but for
  the last 64, where the two resamplers' flushes differ, and lengths within one
  1024-sample AAC frame, the end padding PyAV trims and torchcodec keeps.

Those comparisons skip without torchcodec. The rest need only PyAV, as on ROCm
and in CI: the frames and samples against what was encoded, the caps, and which
failures are the upload's (400) and which the server's.
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mstar.api_server import media_io
from mstar.model import media_limits
from mstar.model.components import video_decode
from mstar.model.components.audio_features import load_speech_file, speech_file_rate

av = pytest.importorskip("av")

FRAMES, FPS, WIDTH, HEIGHT = 12, 6, 96, 64
VIDEO = {"h264.mp4": "libx264", "vp9.webm": "libvpx-vp9", "vp8.webm": "libvpx"}
# container format, codec, sample rate
AUDIO = {"m4a": ("mp4", "aac", 44100), "webm": ("webm", "libopus", 48000)}
SECONDS, TONE, RATE = 1.5, 440.0, 16000


def _block_torchcodec(monkeypatch) -> None:
    """The ROCm install: no torchcodec to import."""
    monkeypatch.setitem(sys.modules, "torchcodec", None)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)


@pytest.fixture
def no_torchcodec(monkeypatch):
    _block_torchcodec(monkeypatch)
    assert media_limits.ffmpeg_unavailable()


def _needs_torchcodec():
    if reason := media_limits.ffmpeg_unavailable():
        pytest.skip(f"torchcodec is the reference here; {reason}")


def _needs_encoder(codec: str) -> None:
    if codec not in av.codecs_available:
        pytest.skip(f"this PyAV build has no {codec} encoder")


def _colors(i: int) -> list[tuple[int, int, int]]:
    """Frame ``i``'s top and bottom colours: those of any 13 frames in a row
    differ, and red never equals blue, so a frame out of order or in BGR shows."""
    i %= 13
    return [(16 + 16 * i, 128, 232 - 16 * i), (232 - 16 * i, 48, 16 + 16 * i)]


def _write_video(path, codec: str, frames: int = FRAMES, rotation: int = 0, options=None) -> str:
    """``frames`` frames of ``_colors``, in the container the extension names;
    ``rotation``: the display matrix's counter-clockwise turn, as ``ffmpeg
    -display_rotation`` writes it. libx264 puts B-frames in by default."""
    _needs_encoder(codec)
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=FPS, options=options)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        if rotation:
            if not hasattr(stream, "set_display_rotation"):
                pytest.skip("this PyAV can't write a display matrix (av>=19 can)")
            stream.set_display_rotation(rotation)
        for i in range(frames):
            image = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
            image[: HEIGHT // 2], image[HEIGHT // 2:] = _colors(i)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())
    return str(path)


def _write_audio(path, container: str, codec: str, rate: int, seconds: float = SECONDS) -> str:
    _needs_encoder(codec)
    with av.open(str(path), "w", format=container) as out:
        stream = out.add_stream(codec, rate=rate, layout="mono")
        t = np.arange(int(rate * seconds)) / rate
        signal = (0.5 * np.sin(2 * np.pi * TONE * t)).astype(np.float32)[None]
        for start in range(0, signal.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(signal[:, start:start + 1024]), format="fltp", layout="mono",
            )
            frame.rate, frame.pts, frame.time_base = rate, start, Fraction(1, rate)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return str(path)


def _assert_frames_are(frames: torch.Tensor, indices: list[int]) -> None:
    """``frames`` ([n, 3, H, W], uint8 or in [0, 1]) are the encoded frames
    ``indices``: each half's mean colour within 10 levels of what was encoded
    (VP8 is lossy; the colours differ by 16 a frame)."""
    frames = frames * 255 if frames.is_floating_point() else frames.float()
    assert tuple(frames.shape) == (len(indices), 3, HEIGHT, WIDTH)
    for frame, i in zip(frames, indices, strict=True):
        halves = torch.stack([
            frame[:, 4:HEIGHT // 2 - 4, 4:-4].mean(dim=(1, 2)),
            frame[:, HEIGHT // 2 + 4:-4, 4:-4].mean(dim=(1, 2)),
        ])
        expected = torch.tensor(_colors(i), dtype=torch.float32)
        assert torch.allclose(halves, expected, atol=10), f"frame {i}: {halves.tolist()} != {expected.tolist()}"


def _tone(samples: torch.Tensor) -> float:
    spectrum = np.abs(np.fft.rfft(samples.double().numpy()))
    return float(np.argmax(spectrum)) * RATE / samples.shape[-1]


def _torchcodec_frames(path: str) -> tuple[torch.Tensor, object]:
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(path, seek_mode="exact")
    return decoder.get_frames_in_range(0, len(decoder)).data, decoder.metadata


def _rotated(tmp_path) -> str:
    return _write_video(tmp_path / "rotated.mp4", "libx264", rotation=90)


# ---------------------------------------------------------------------------
# PyAV against torchcodec (skip without torchcodec)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [*VIDEO, "rotated.mp4"])
def test_pyav_decodes_torchcodecs_frames(tmp_path, name):
    _needs_torchcodec()
    path = _rotated(tmp_path) if name == "rotated.mp4" else _write_video(tmp_path / name, VIDEO[name])
    ref, meta = _torchcodec_frames(path)
    got = video_decode.pyav_frames(path)
    assert got.shape == ref.shape
    assert (got.int() - ref.int()).abs().max() <= 2
    ours = video_decode.pyav_metadata(path)
    assert ours["num_frames"] == meta.num_frames == FRAMES
    assert (ours["height"], ours["width"]) == (meta.height, meta.width) == tuple(ref.shape[-2:])
    for key in ("average_fps", "duration_seconds", "begin_stream_seconds", "end_stream_seconds"):
        assert ours[key] == pytest.approx(getattr(meta, key), rel=1e-6, abs=1e-9), key
    if name == "rotated.mp4":
        assert tuple(got.shape[-2:]) == (WIDTH, HEIGHT)


def test_sampled_frames_match_through_both_paths(tmp_path, monkeypatch):
    """The GOP-split torchcodec decode and the one PyAV decoder pick the same
    frames, in the order asked, from a path or from the file's bytes."""
    _needs_torchcodec()
    path = _write_video(tmp_path / "clip.mp4", "libx264")
    encoded = torch.frombuffer(bytearray(open(path, "rb").read()), dtype=torch.uint8)
    indices = [7, 2, 2, 11, 0]
    ref = video_decode.decode_frames_at(path, indices)
    with monkeypatch.context() as m:
        _block_torchcodec(m)
        for source in (path, encoded):
            assert torch.equal(video_decode.decode_frames_at(source, indices), ref)


def test_load_video_matches_through_both_paths(tmp_path, monkeypatch):
    from mstar.model.base import Model

    _needs_torchcodec()
    path = _write_video(tmp_path / "clip.webm", "libvpx-vp9")
    ref = Model.load_video(None, path, "cpu")
    with monkeypatch.context() as m:
        _block_torchcodec(m)
        got = Model.load_video(None, path, "cpu")
    assert torch.equal(got.data, ref.data)
    for key in ("num_frames", "average_fps", "duration_seconds", "height", "width"):
        assert got.metadata[key] == pytest.approx(ref.metadata[key], rel=1e-6), key


def test_qwen3_5_samples_the_same_frames_through_both_paths(tmp_path, monkeypatch):
    _needs_torchcodec()
    processor = _qwen_video_processor()
    from mstar.model.qwen3_5 import video as qwen_video

    path = _write_video(tmp_path / "clip.webm", "libvpx-vp9", frames=30)
    ref = qwen_video.sample_video(path, processor)
    with monkeypatch.context() as m:
        _block_torchcodec(m)
        m.setattr(qwen_video, "ffmpeg_unavailable", media_limits.ffmpeg_unavailable)
        got = qwen_video.sample_video(path, processor)
    assert torch.equal(got.frames, ref.frames)
    assert _plain(got.metadata) == {**_plain(ref.metadata), "video_backend": "pyav"}


def _plain(metadata: dict) -> dict:
    return {k: v.tolist() if hasattr(v, "tolist") else v for k, v in metadata.items()}


@pytest.mark.parametrize("ext", AUDIO)
def test_pyav_decodes_torchcodecs_samples(tmp_path, monkeypatch, ext):
    _needs_torchcodec()
    from torchcodec.decoders import AudioDecoder

    path = _write_audio(tmp_path / f"tone.{ext}", *AUDIO[ext])
    ref = media_io.torchcodec_samples_capped(path, 10.0, sample_rate=RATE, num_channels=1)
    got = media_io.pyav_samples_capped(path, 10.0, sample_rate=RATE, num_channels=1)
    assert got.sample_rate == ref.sample_rate == RATE
    assert got.pts_seconds == pytest.approx(ref.pts_seconds, abs=1e-6)
    # torchcodec keeps the AAC end padding PyAV trims: at most one 1024-sample frame
    assert abs(ref.data.shape[1] - got.data.shape[1]) <= math.ceil(1024 * RATE / AUDIO[ext][2])
    n = min(ref.data.shape[1], got.data.shape[1]) - 64
    torch.testing.assert_close(got.data[:, :n], ref.data[:, :n], atol=1e-5, rtol=0)

    header = AudioDecoder(path).metadata
    rate, seconds = media_io.pyav_audio_header(path)
    assert rate == header.sample_rate
    if header.duration_seconds_from_header is None:
        assert seconds is None
    else:
        assert seconds == pytest.approx(header.duration_seconds_from_header, abs=1e-6)

    speech = load_speech_file(path, RATE, 10.0)
    with monkeypatch.context() as m:
        _block_torchcodec(m)
        speech_pyav = load_speech_file(path, RATE, 10.0)
    n = min(len(speech), len(speech_pyav)) - 64
    torch.testing.assert_close(speech_pyav[:n], speech[:n], atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
# PyAV alone: the ROCm path
# ---------------------------------------------------------------------------


def _qwen_video_processor():
    pytest.importorskip("transformers")
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    return Qwen3VLVideoProcessor()


@pytest.mark.parametrize("name", VIDEO)
def test_every_frame_and_its_metadata(tmp_path, no_torchcodec, name):
    from mstar.model.base import Model

    path = _write_video(tmp_path / name, VIDEO[name])
    loaded = Model.load_video(None, path, "cpu")
    _assert_frames_are(loaded.data, list(range(FRAMES)))
    meta = loaded.metadata
    assert (meta["num_frames"], meta["height"], meta["width"]) == (FRAMES, HEIGHT, WIDTH)
    # WebM keeps times in whole milliseconds: 12 frames of 167 ms at 6 fps
    assert meta["average_fps"] == pytest.approx(FPS, rel=1e-3)
    assert meta["duration_seconds"] == pytest.approx(FRAMES / FPS, rel=1e-3)


def test_a_rotated_clip_comes_upright(tmp_path, no_torchcodec):
    """A display matrix of 90 degrees counter-clockwise, which torchcodec turns
    the same way (compared above): what was encoded on top lands on the left."""
    path = _rotated(tmp_path)
    indices = [0, 5]
    frames = video_decode.pyav_frames(path, indices).float()
    assert tuple(frames.shape) == (2, 3, WIDTH, HEIGHT)
    for frame, i in zip(frames, indices, strict=True):
        halves = torch.stack([
            frame[:, 4:-4, 4:HEIGHT // 2 - 4].mean(dim=(1, 2)),
            frame[:, 4:-4, HEIGHT // 2 + 4:-4].mean(dim=(1, 2)),
        ])
        expected = torch.tensor(_colors(i), dtype=torch.float32)
        assert torch.allclose(halves, expected, atol=10), f"frame {i}: {halves.tolist()} != {expected.tolist()}"
    meta = video_decode.pyav_metadata(path)
    assert (meta["height"], meta["width"], meta["rotation"]) == (WIDTH, HEIGHT, 90.0)


@pytest.mark.parametrize("name", ["clip.ts", "clip.avi"])
def test_b_frames_number_by_presentation_time(tmp_path, no_torchcodec, name):
    """B-frames reach the demuxer out of display order: frames are numbered in
    display order, by each packet's pts. (torchcodec 0.17 can't decode some of
    these frames, so this checks against what was encoded.)"""
    path = _write_video(tmp_path / name, "libx264")
    assert video_decode.pyav_metadata(path)["num_frames"] == FRAMES
    _assert_frames_are(video_decode.pyav_frames(path), list(range(FRAMES)))
    indices = [9, 1, 4]
    _assert_frames_are(video_decode.pyav_frames(path, indices), indices)


def test_a_stream_cut_before_its_keyframe_gives_the_next_frame_that_decodes(tmp_path, no_torchcodec):
    """A capture that starts mid-GOP: its first packets don't decode. Each index
    keeps its own frame time and gets the first frame at or after it, so the
    last index is still the clip's last frame."""
    source = _write_video(tmp_path / "gop.ts", "libx264", frames=24, options={"g": "8", "bf": "2"})
    cut = str(tmp_path / "cut.ts")
    with av.open(source) as inp, av.open(cut, "w") as out:
        copy = out.add_stream_from_template(inp.streams.video[0])
        packets = [p for p in inp.demux(inp.streams.video[0]) if p.dts is not None]
        for packet in packets[3:]:  # the keyframe and the two frames after it
            packet.stream = copy
            out.mux(packet)
    meta = video_decode.pyav_metadata(cut)
    assert meta["num_frames"] == 21
    assert len(video_decode.pyav_frames(cut)) < 21  # what decodes
    _assert_frames_are(video_decode.pyav_frames(cut, [20]), [23])


def test_a_raw_stream_is_the_uploads_error(tmp_path, no_torchcodec):
    """A raw H.264 stream has no packet times to number frames by; torchcodec
    can't index it either."""
    from mstar.model.base import Model

    path = _write_video(tmp_path / "clip.h264", "libx264")
    with pytest.raises(media_limits.UndecodableMediaError):
        Model.load_video(None, path, "cpu")


def test_sampled_frames_come_in_the_order_asked(tmp_path, no_torchcodec):
    path = _write_video(tmp_path / "clip.webm", "libvpx-vp9")
    indices = [7, 2, 2, 11, 0]
    _assert_frames_are(video_decode.decode_frames_at(path, indices), indices)
    halved = video_decode.decode_frames_at(path, indices, transform=lambda f: f[..., ::2])
    assert tuple(halved.shape) == (5, 3, HEIGHT, WIDTH // 2)
    assert video_decode.pyav_frames(path, []).shape == (0, 3, HEIGHT, WIDTH)


def test_a_frame_past_the_end_is_the_uploads_error(tmp_path, no_torchcodec):
    path = _write_video(tmp_path / "clip.mp4", "libx264")
    with pytest.raises(media_limits.UndecodableMediaError), media_limits.decoding_upload(path, "the video"):
        video_decode.decode_frames_at(path, [3, FRAMES])


def test_the_pixel_cap_stops_the_decode(tmp_path, no_torchcodec, monkeypatch):
    from mstar.model.base import Model

    path = _write_video(tmp_path / "clip.mp4", "libx264")
    monkeypatch.setenv("MSTAR_MAX_VIDEO_PIXELS", str(HEIGHT * WIDTH * (FRAMES - 1)))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_PIXELS"):
        Model.load_video(None, path, "cpu")
    monkeypatch.setenv("MSTAR_MAX_VIDEO_PIXELS", str(HEIGHT * WIDTH * FRAMES))
    assert Model.load_video(None, path, "cpu").data.shape[0] == FRAMES


def test_qwen3_5_samples_its_frames(tmp_path, no_torchcodec, monkeypatch):
    """What transformers' torchcodec reader would hand the processor: the
    indices its ``sample_frames`` picks from the clip's real frame count and
    rate (a WebM header has no frame count), and those frames."""
    processor = _qwen_video_processor()
    from transformers.video_utils import VideoMetadata

    from mstar.model.qwen3_5 import video as qwen_video

    monkeypatch.setattr(qwen_video, "ffmpeg_unavailable", media_limits.ffmpeg_unavailable)
    path = _write_video(tmp_path / "clip.webm", "libvpx-vp9", frames=12)
    sampled = qwen_video.sample_video(path, processor)
    expected = processor.sample_frames(
        VideoMetadata(total_num_frames=FRAMES, fps=FPS, duration=FRAMES / FPS, height=HEIGHT, width=WIDTH),
        num_frames=processor.num_frames, fps=processor.fps,
    )
    indices = [int(i) for i in expected]
    assert [int(i) for i in sampled.metadata["frames_indices"]] == indices
    assert sampled.metadata["total_num_frames"] == FRAMES
    assert sampled.metadata["fps"] == pytest.approx(FPS, rel=1e-3)  # WebM's millisecond times
    _assert_frames_are(sampled.frames, indices)


def test_vjepa2_reads_the_clip_with_pyav(tmp_path, no_torchcodec, monkeypatch):
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    path = _write_video(tmp_path / "clip.mp4", "libx264")
    model = object.__new__(VJepa2Model)
    model.config = SimpleNamespace(frames_per_clip=8)
    loaded = model.load_video(path, "cpu")
    assert loaded.metadata["original_num_frames"] == FRAMES
    assert loaded.metadata["sampled_indices"] == [0, 1, 3, 4, 6, 7, 9, 10]
    assert bytes(loaded.data.numpy()) == open(path, "rb").read()
    monkeypatch.setenv("MSTAR_MAX_VIDEO_PIXELS", str(HEIGHT * WIDTH * 7))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_PIXELS"):
        model.load_video(path, "cpu")


@pytest.mark.parametrize("ext", AUDIO)
def test_compressed_audio_decodes(tmp_path, no_torchcodec, ext):
    from mstar.api_server.openai.serving_transcriptions import audio_duration_seconds

    path = _write_audio(tmp_path / f"tone.{ext}", *AUDIO[ext])
    samples = load_speech_file(path, RATE, 10.0)
    assert samples.dtype == torch.float32 and samples.dim() == 1
    # within one codec frame of what was encoded
    assert abs(len(samples) - SECONDS * RATE) <= 1024 * RATE / AUDIO[ext][2]
    assert _tone(samples) == pytest.approx(TONE, abs=2)
    assert 0.3 < samples.square().mean().sqrt() < 0.4  # 0.5 / sqrt(2)
    assert speech_file_rate(path) == AUDIO[ext][2]
    # the M4A's header holds its length; a WebM's Opus track declares none
    for seconds in (media_limits.probe_audio_seconds(path), audio_duration_seconds(path)):
        if ext == "m4a":
            assert seconds == pytest.approx(SECONDS, abs=0.05)
        else:
            assert seconds is None


def test_audio_that_changes_rate_midway_decodes(tmp_path, no_torchcodec):
    """Two ADTS AAC streams back to back, at 44.1 and 48 kHz: PyAV's
    resampler refuses frames unlike its first, so a new one takes over where
    the rate changes."""
    first = _write_audio(tmp_path / "a.aac", "adts", "aac", 44100, seconds=1.0)
    second = _write_audio(tmp_path / "b.aac", "adts", "aac", 48000, seconds=1.0)
    joined = tmp_path / "joined.aac"
    joined.write_bytes(open(first, "rb").read() + open(second, "rb").read())
    samples = media_io.pyav_samples_capped(str(joined), 10.0, sample_rate=RATE, num_channels=1)
    # both seconds, give or take each stream's encoder delay and end padding
    assert samples.data.shape[1] == pytest.approx(2 * RATE, abs=0.15 * RATE)
    assert _tone(samples.data[0]) == pytest.approx(TONE, abs=2)


@pytest.mark.parametrize("ext", AUDIO)
def test_audio_past_the_cap_is_refused(tmp_path, no_torchcodec, ext):
    path = _write_audio(tmp_path / f"tone.{ext}", *AUDIO[ext])
    with pytest.raises(media_io.AudioTooLongError):
        load_speech_file(path, RATE, 1.0)
    with pytest.raises(media_io.AudioTooLongError):
        media_io.pyav_samples_capped(path, 1.0)


@pytest.mark.parametrize("ext", AUDIO)
def test_a_reference_clip_is_checked_with_pyav(tmp_path, no_torchcodec, monkeypatch, ext):
    path = _write_audio(tmp_path / f"tone.{ext}", *AUDIO[ext])
    media_io.check_ref_audio(path, "soundfile+torchcodec")
    assert tmp_path.joinpath(f"tone.{ext}").exists()
    # the M4A is refused on its header, the WebM (no length in it) as it decodes
    monkeypatch.setattr(media_io, "MAX_REF_AUDIO_SECONDS", 1.0)
    with pytest.raises(media_io.RefAudioTooLongError):
        media_io.check_ref_audio(path, "torchcodec")
    assert not tmp_path.joinpath(f"tone.{ext}").exists()


def test_what_pyav_refuses_is_the_uploads_error(tmp_path, no_torchcodec):
    from mstar.model.base import load_video_pyav

    garbage = tmp_path / "x.m4a"
    garbage.write_bytes(bytes(range(256)) * 64)
    with pytest.raises(media_limits.UndecodableMediaError):
        load_speech_file(str(garbage), RATE, 10.0)
    with pytest.raises(media_limits.UndecodableMediaError):
        load_video_pyav(str(garbage), "cpu")
    # a video with no audio track
    silent = _write_video(tmp_path / "silent.mp4", "libx264")
    with pytest.raises(media_limits.UndecodableMediaError):
        load_speech_file(silent, RATE, 10.0)


def test_no_pyav_is_the_servers_error(tmp_path, monkeypatch):
    from mstar.model.base import load_video_pyav

    audio = _write_audio(tmp_path / "tone.m4a", *AUDIO["m4a"])
    video = _write_video(tmp_path / "clip.mp4", "libx264")
    _block_torchcodec(monkeypatch)
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(ImportError, match="PyAV"):
        load_speech_file(audio, RATE, 10.0)
    with pytest.raises(ImportError, match="PyAV"):
        load_video_pyav(video, "cpu")
    # nor is the reference clip a voice-cloning model is given
    with pytest.raises(ImportError, match="PyAV"):
        media_io.check_ref_audio(audio, "soundfile+torchcodec")


def test_cosmos3_retries_with_pyav_what_torchcodec_refuses(tmp_path, monkeypatch):
    from mstar.model.base import Model
    from mstar.model.cosmos3.cosmos3_model import Cosmos3Model

    path = _write_video(tmp_path / "clip.mp4", "libx264")

    def refuse(self, filepath, device):
        raise RuntimeError("torchcodec refused it")

    monkeypatch.setattr(Model, "load_video", refuse)
    monkeypatch.setattr(media_limits, "ffmpeg_unavailable", lambda: None)
    model = object.__new__(Cosmos3Model)
    _assert_frames_are(model.load_video(path, "cpu").data, list(range(FRAMES)))
    # where torchcodec can't load, the base decoded with PyAV already
    monkeypatch.setattr(media_limits, "ffmpeg_unavailable", lambda: "it failed to load")
    with pytest.raises(RuntimeError, match="torchcodec refused it"):
        model.load_video(path, "cpu")


def test_pyav_out_of_memory_is_the_servers_error(tmp_path):
    import errno

    upload = tmp_path / "clip.mp4"
    upload.write_bytes(b"")
    with pytest.raises(av.error.MemoryError), media_limits.decoding_upload(str(upload), "the video"):
        raise av.error.MemoryError(errno.ENOMEM, "Cannot allocate memory")
    with pytest.raises(media_limits.UndecodableMediaError), media_limits.decoding_upload(str(upload), "the video"):
        raise av.error.InvalidDataError(errno.EINVAL, "Invalid data found when processing input")
