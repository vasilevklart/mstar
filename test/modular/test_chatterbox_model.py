"""CPU contract tests for the Chatterbox model: registry, graph, partitions,
prompt processing, the conductor state machine and the T3 step declaration.
No weights are loaded: the model object is built without ``__init__``, or with
the checkpoint lookup and the tokenizer stubbed (``_no_checkpoint``)."""

import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from mstar.engine.accelerator_graph_config import BatchedAcceleratorGraphConfig, PackedAcceleratorGraphConfig
from mstar.engine.engine import ExecutingBatch
from mstar.engine.precision import NodePrecision
from mstar.engine.resources import StepContext, apply_yaml_overrides
from mstar.engine.resources.attn.config import AttentionSpec
from mstar.engine.resources.kv.config import KVSpec
from mstar.engine.resources.position.config import PositionSpec
from mstar.engine.resources.sampler.config import SamplerSpec
from mstar.engine.state import SampleSettings, host
from mstar.engine.state.adapters import node_handles, node_resources
from mstar.model.chatterbox.chatterbox_model import (
    PREV_TOKEN,
    REF_AUDIO,
    SPEECH_TOKENS,
    TEXT_INPUTS,
    VOICE_KEY,
    ChatterboxModel,
    _stream_ramp,
    encoder_buckets,
    flow_max_tokens,
    solve_buckets,
    vocoder_buckets,
    vocoder_max_frames,
    vocoder_uncached_max_frames,
    voice_key_for,
)
from mstar.model.chatterbox.components.s3gen import ReferenceConditioning, S3Gen
from mstar.model.chatterbox.components.s3gen_graphs import vocoder_bucket
from mstar.model.chatterbox.components.s3gen_hift import HiFTGenerator
from mstar.model.chatterbox.config import (
    COND_LABEL,
    S3GEN_NODE,
    S3GEN_STREAM,
    T3_ATTN,
    T3_KV,
    T3_POS,
    T3_SAMPLER,
    UNCOND_LABEL,
    ChatterboxConfig,
    S3GenConfig,
    S3GenHiFTConfig,
    T3Config,
)
from mstar.model.chatterbox.submodules import (
    BuiltinT3Voice,
    S3GenSubmodule,
    T3Submodule,
    VoiceCache,
    encoder_region,
    max_reference_tokens,
    solve_region,
    vocoder_region,
)
from mstar.model.registry import HF_MODELS, get_model_class, model_init_kwargs
from mstar.model.submodule_base import END_PARTITION, InputMetadata, ModelInputsFromEngine, engine_step
from mstar.streaming.stream_buffer import StreamBuffer

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


class _TokenizerStub:
    def __init__(self, n=5):
        self.n = n
        self.last_text = None

    def __call__(self, text):
        self.last_text = text
        return torch.arange(1, self.n + 1, dtype=torch.long)


def _sampler_spec(model: ChatterboxModel) -> SamplerSpec:
    return next(s for s in node_resources(model) if isinstance(s, SamplerSpec))


def _make_model(variant: str = "chatterbox", voices_dir=None) -> ChatterboxModel:
    model = object.__new__(ChatterboxModel)
    model.config = ChatterboxConfig.from_variant(variant)
    model._t3_dtype = torch.bfloat16
    model.tokenizer = _TokenizerStub()
    model.voices_dir = voices_dir
    model.local_dir = "/nonexistent"
    model._submodule_cache = {}
    model._shared = {}
    return model


@pytest.fixture(autouse=True)
def _no_checkpoint(monkeypatch, tmp_path):
    """``__init__`` resolves the checkpoint snapshot for its tokenizer; without a
    cached one that downloads the whole repo. The config tests here need
    neither."""
    monkeypatch.setattr(
        "mstar.model.chatterbox.chatterbox_model.resolve_snapshot", lambda *args, **kwargs: str(tmp_path),
    )
    monkeypatch.setattr(ChatterboxModel, "_build_text_tokenizer", lambda self: _TokenizerStub())


def _step_context(graph_walk: str, request_ids: list[str]) -> StepContext:
    return StepContext(
        request_ids=tuple(request_ids), graph_walk=graph_walk,
        slot=None, capture=False, plan_results={},
    )


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_config_variants_match_the_checkpoints():
    en = ChatterboxConfig.chatterbox()
    assert en.t3.cond_len == 34 and en.t3.backbone.kind == "llama"
    assert en.t3.backbone.num_hidden_layers == 30 and en.t3.speech_vocab_size == 8194
    assert en.t3.text_pos_table_size == 2050 and en.t3.speech_pos_table_size == 4100
    assert en.generation.cfg_weight == 0.5 and en.generation.min_p == 0.05

    tb = ChatterboxConfig.turbo()
    assert tb.is_turbo and tb.t3.backbone.is_gpt2
    assert tb.t3.cond_len == 1 + 375 and tb.t3.speech_vocab_size == 6563
    assert tb.t3.backbone.num_hidden_layers == 24 and tb.t3.speech_head_bias
    assert not tb.t3.duplicate_bos_in_prefill and tb.s3gen.meanflow
    assert tb.generation.cfg_weight == 0.0 and tb.generation.n_cfm_timesteps == 2
    assert tb.trailing_silence_tokens == 3 and tb.s3gen.hift.upsample_factor == 480

    assert ChatterboxConfig.from_model_path("ResembleAI/chatterbox-turbo").is_turbo
    assert not ChatterboxConfig.from_model_path("ResembleAI/chatterbox").is_turbo
    with pytest.raises(ValueError):
        ChatterboxConfig.from_variant("nano")
    assert T3Config.turbo().backbone.max_position_embeddings == 8196


# ---------------------------------------------------------------------------
# registry, graph, partitions, yaml
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key,repo,yaml_name", [
    ("chatterbox", "ResembleAI/chatterbox", "chatterbox.yaml"),
    ("chatterbox_turbo", "ResembleAI/chatterbox-turbo", "chatterbox_turbo.yaml"),
])
def test_registry_graph_and_yaml_are_consistent(key, repo, yaml_name):
    assert get_model_class(key) is ChatterboxModel
    assert HF_MODELS[key] == {"model_path_hf": repo}
    model = _make_model("turbo" if "turbo" in key else "chatterbox")

    walks = model.get_graph_walk_graphs()
    assert set(walks) == {"prefill", "prefill_voice", "decode", "s3gen_chunk", "s3gen_chunk_voice"}
    assert model.nodes == ["T3", "s3gen", "voice_encoder"]
    assert [p.name for p in model.get_partitions()] == ["T3", "S3Gen"]
    topo = model.get_partition_topology()
    assert topo.connections[0].edge_name == SPEECH_TOKENS
    policy = topo.connections[0].chunk_policy_factory()
    assert policy.is_ready(model.config.stream_first_chunk_tokens)
    assert not policy.is_ready(model.config.stream_first_chunk_tokens - 1)
    model.config.stream_chunk_tokens = 0
    offline = topo.connections[0].chunk_policy_factory()
    assert not offline.is_ready(model.config.t3.max_speech_tokens)  # flushes at producer done

    specs = node_resources(model)
    kv = next(s for s in specs if isinstance(s, KVSpec))
    assert kv.nodes == {"T3"} and kv.config.num_layers == model.config.t3.backbone.num_hidden_layers
    assert kv.config.head_dim == 64 and kv.config.num_kv_heads == 16
    pos = next(s for s in specs if isinstance(s, PositionSpec))
    if model.config.is_turbo:
        assert pos.config.llama31_params == {}
    else:
        assert pos.config.rope_scale == 8.0 and pos.config.old_context_len == 8192
    sampler = next(s for s in specs if isinstance(s, SamplerSpec))
    assert sampler.vocab_size == model.config.t3.speech_vocab_size
    assert next(s for s in specs if isinstance(s, AttentionSpec)).config.kv_cache == T3_KV

    serving = yaml.safe_load((CONFIGS / yaml_name).read_text(encoding="utf-8"))
    assert serving["model"] == key
    apply_yaml_overrides(specs, serving)
    # the pool the yaml sizes (and validate_config_yaml checks) is the one built
    assert kv.config.page_size == 64
    assert kv.config.max_num_pages == serving["resources"][T3_KV]["max_num_pages"]

    worker_graphs = model.get_worker_graphs(str(CONFIGS / yaml_name))
    by_walk = {next(iter(wg.graph_walks)): wg for wg in worker_graphs}
    assert set(by_walk) == set(walks)
    assert by_walk["s3gen_chunk"].consumes_stream and by_walk["s3gen_chunk_voice"].consumes_stream
    assert not by_walk["prefill_voice"].consumes_stream
    assert all(wg.ranks == [0] for wg in worker_graphs)


def _first_chunk_audio_s(cfg: ChatterboxConfig) -> float:
    """Audio the first streamed chunk carries: its tokens less the encoder's
    look-ahead, as mel frames, less the frames the vocoder holds back."""
    s3 = cfg.s3gen
    tokens = cfg.stream_first_chunk_tokens - s3.encoder.pre_lookahead_len
    frames = tokens * s3.token_mel_ratio - cfg.stream_mel_cache_frames
    return frames * s3.mel.hop_size / s3.sample_rate


def test_the_first_chunk_covers_the_wait_for_the_second():
    # At 4 to 8 streams the second chunk lands about 0.95 s after the first
    # (H200); the old 15-token first chunk carried 0.32 s and stalled there.
    english = ChatterboxConfig.from_variant("chatterbox")
    assert _first_chunk_audio_s(english) == pytest.approx(1.12)
    policy = _make_model("chatterbox").get_partition_topology().connections[0].chunk_policy_factory()
    assert policy.is_ready(35) and not policy.is_ready(34)
    # not measured on these two; they keep the old first chunk
    for variant in ("multilingual", "turbo"):
        assert ChatterboxConfig.from_variant(variant).stream_first_chunk_tokens == 15


def test_cli_adapter_and_benchmark_entries_are_registered():
    repo_root = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, repo_root)
    try:
        from benchmark.base import Chatterbox, ModelType, RequestType
        from mstar.api_server.openai.adapters import ADAPTER_REGISTRY, ChatterboxAdapter
        from mstar.cli.main import DEFAULT_CONFIGS, _next_steps

        assert DEFAULT_CONFIGS["chatterbox"] == "chatterbox.yaml"
        assert DEFAULT_CONFIGS["chatterbox_turbo"] == "chatterbox_turbo.yaml"
        assert DEFAULT_CONFIGS["chatterbox_multilingual"] == "chatterbox_multilingual.yaml"
        assert 'language_id="fr"' in _next_steps("chatterbox_multilingual", "0.0.0.0", 8000)
        assert isinstance(ADAPTER_REGISTRY["chatterbox"], ChatterboxAdapter)
        assert isinstance(ADAPTER_REGISTRY["chatterbox_turbo"], ChatterboxAdapter)
        assert 'voice="default"' in _next_steps("chatterbox", "0.0.0.0", 8000)
        bench = ModelType.CHATTERBOX.inst()
        assert isinstance(bench, Chatterbox)
        assert bench.get_supported_modalities() == {RequestType.T2S}
        assert bench.get_hf_url() == "ResembleAI/chatterbox"
    finally:
        sys.path.remove(repo_root)


def _wav_bytes(seconds: float = 0.5, rate: int = 24000) -> bytes:
    """A real mono 16-bit WAV of silence: the adapter opens reference clips."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(2 * int(seconds * rate)))
    return buf.getvalue()


def test_speech_adapter_fetches_a_reference_url_only_when_the_server_allows(tmp_path, monkeypatch):
    from mstar.api_server import media_io
    from mstar.api_server.openai.adapters import ChatterboxAdapter

    req = SimpleNamespace(
        input="Hi", voice=None, temperature=None, top_p=None, seed=None,
        model_extra={"ref_audio": "http://example.invalid/ref.wav"},
    )
    fetched = []
    clip = tmp_path / "fetched.wav"

    def fetch(url, upload_dir):
        fetched.append(url)
        clip.write_bytes(_wav_bytes())
        return "audio", str(clip)

    monkeypatch.setattr(media_io, "save_remote_url", fetch)
    monkeypatch.delenv("MSTAR_ALLOW_REMOTE", raising=False)
    with pytest.raises(ValueError, match="Remote media fetch is disabled"):
        ChatterboxAdapter().speech_to_request(req, tmp_path)
    assert fetched == []
    monkeypatch.setenv("MSTAR_ALLOW_REMOTE", "1")
    args = ChatterboxAdapter().speech_to_request(req, tmp_path)
    assert fetched == ["http://example.invalid/ref.wav"] and args.file_paths == {"audio": [str(clip)]}


def test_speech_adapter_refuses_server_paths(tmp_path):
    from mstar.api_server.openai.adapters import ChatterboxAdapter

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    elsewhere = tmp_path / "elsewhere.wav"
    elsewhere.write_bytes(b"RIFF")
    (uploads / "escape.wav").symlink_to(elsewhere)
    (uploads / "mine.wav").write_bytes(b"RIFF")

    def request(ref):
        req = SimpleNamespace(
            input="Hi", voice=None, temperature=None, top_p=None, seed=None, model_extra={"ref_audio": ref},
        )
        return ChatterboxAdapter().speech_to_request(req, uploads)

    for ref in ("/etc/hostname", str(elsewhere), str(uploads / ".." / "elsewhere.wav"), str(uploads / "escape.wav"),
                str(uploads / "mine.wav")):
        with pytest.raises(ValueError, match="server file paths are refused"):
            request(ref)


def test_speech_adapter_maps_voice_and_reference_audio(tmp_path):
    from mstar.api_server.openai.adapters import ChatterboxAdapter

    req = SimpleNamespace(
        input="Hello", voice="default", temperature=0.7, top_p=0.9, seed=3,
        model_extra={"exaggeration": 0.8, "cfg_weight": 0.3, "speed": 1.2},
    )
    args = ChatterboxAdapter().speech_to_request(req, tmp_path)
    assert args.text == "Hello" and args.output_modalities == ["audio"]
    assert args.input_modalities == ["text"] and args.file_paths is None
    assert args.model_kwargs["voice"] == "default"
    assert args.model_kwargs["exaggeration"] == 0.8 and args.model_kwargs["cfg_weight"] == 0.3
    assert args.model_kwargs["temperature"] == 0.7 and args.model_kwargs["seed"] == 3

    req = SimpleNamespace(
        input="Hi", voice=None, temperature=None, top_p=None, seed=None,
        model_extra={"ref_audio": "data:audio/wav;base64," + base64.b64encode(_wav_bytes()).decode()},
    )
    args = ChatterboxAdapter().speech_to_request(req, tmp_path)
    assert args.input_modalities == ["text", "audio"]
    (path,) = args.file_paths["audio"]
    assert path.startswith(str(tmp_path)) and open(path, "rb").read() == _wav_bytes()
    assert "ref_audio" not in args.model_kwargs


# ---------------------------------------------------------------------------
# prompt processing
# ---------------------------------------------------------------------------


def test_process_prompt_builtin_voice_emits_text_only():
    model = _make_model()
    out = model.process_prompt("hello", ["text"], ["audio"], voice="default").new_input_tensors
    assert set(out) == {TEXT_INPUTS}
    assert out[TEXT_INPUTS][0].tolist() == [1, 2, 3, 4, 5]
    out = model.process_prompt("hello", ["text"], ["audio"]).new_input_tensors
    assert set(out) == {TEXT_INPUTS}


def test_process_prompt_reference_audio_is_keyed_and_capped():
    model = _make_model()
    wav = torch.rand(40 * 24000) - 0.5
    out = model.process_prompt(
        "hello", ["text", "audio"], ["audio"], tensors={"audio_inputs": [wav]},
    ).new_input_tensors
    assert set(out) == {TEXT_INPUTS, REF_AUDIO, VOICE_KEY}
    assert out[REF_AUDIO][0].numel() == 30 * 24000  # capped at 30 s
    assert out[VOICE_KEY][0].dtype == torch.long
    assert torch.equal(out[VOICE_KEY][0], voice_key_for(wav[: 30 * 24000]))
    assert not torch.equal(out[VOICE_KEY][0], voice_key_for(wav[1 : 30 * 24000 + 1]))


def test_process_prompt_turbo_rejects_short_reference():
    model = _make_model("turbo")
    with pytest.raises(ValueError, match="longer than 5 s"):
        model.process_prompt(
            "hello", ["text", "audio"], ["audio"],
            tensors={"audio_inputs": [_tone(3.0)]},
        )


def _tone(seconds: float, sr: int = 24000) -> torch.Tensor:
    t = torch.arange(int(seconds * sr)) / sr
    return 0.3 * torch.sin(2 * torch.pi * 220 * t)


# Each of these crashed the voice encoder (500) or cloned noise with a 200
@pytest.mark.parametrize("wav,message", [
    (torch.full((2 * 24000,), float("nan")), "NaN or infinite"),
    (torch.full((2 * 24000,), float("inf")), "NaN or infinite"),
    (torch.cat([_tone(1.0), torch.tensor([float("nan")])]), "NaN or infinite"),
    (torch.tensor([0.1]), "s of sound once silence is trimmed"),
    (_tone(0.016), "s of sound once silence is trimmed"),
    (_tone(0.3), "s of sound once silence is trimmed"),
    # 6.2 s long, but the encoder's trim keeps only the burst (frame-rounded)
    (torch.cat([torch.zeros(3 * 24000), _tone(0.2), torch.zeros(3 * 24000)]), r"has 0\.\d+ s of sound"),
    # the trim is relative to the clip's peak, so it keeps all of these
    (torch.zeros(10 * 24000), "silent"),
    (torch.full((5 * 24000,), 0.05), "silent"),  # a DC offset is not sound
    (1e-4 * torch.randn(5 * 24000, generator=torch.Generator().manual_seed(0)), "silent"),
])
def test_process_prompt_rejects_unusable_reference(wav, message):
    with pytest.raises(ValueError, match=message):
        _make_model().process_prompt("hello", ["text", "audio"], ["audio"], tensors={"audio_inputs": [wav]})


def test_process_prompt_accepts_short_but_usable_reference():
    out = _make_model().process_prompt(
        "hello", ["text", "audio"], ["audio"], tensors={"audio_inputs": [_tone(0.6)]},
    ).new_input_tensors
    assert out[REF_AUDIO][0].numel() == int(0.6 * 24000)


def test_undecodable_reference_is_a_client_error(tmp_path):
    # torchcodec raises RuntimeError, not ImportError, on a node without
    # FFmpeg's shared libraries, which importorskip would not catch
    try:
        import torchcodec  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"torchcodec cannot load here: {exc}")
    bad = tmp_path / "ref.wav"
    bad.write_bytes(b"hello world" * 100)
    with pytest.raises(ValueError, match="could not decode the reference audio") as raised:
        ChatterboxModel._decode_audio(str(bad))
    # the message reaches the client, so it names no server path
    assert str(tmp_path) not in str(raised.value)


def test_empty_reference_is_a_client_error(tmp_path):
    pytest.importorskip("soundfile")
    import wave

    # a header and no frames, at a rate that needs resampling
    path = tmp_path / "empty.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
    with pytest.raises(ValueError, match="Reference audio is empty"):
        ChatterboxModel._decode_audio(str(path))


@pytest.mark.parametrize("prompt,inputs,outputs,kwargs,message", [
    ("", ["text"], ["audio"], {}, "non-empty"),
    ("   ", ["text"], ["audio"], {}, "non-empty"),
    ("hi", ["image", "text"], ["audio"], {}, "optional reference audio"),
    ("hi", ["text"], ["text"], {}, "audio output only"),
    ("hi", ["text"], ["audio"], {"voice": "nobody"}, "no voices_dir"),
])
def test_process_prompt_rejects_bad_requests(prompt, inputs, outputs, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _make_model().process_prompt(prompt, inputs, outputs, **kwargs)


def test_process_prompt_enforces_text_limit():
    model = _make_model()
    model.tokenizer = _TokenizerStub(n=model.config.max_text_tokens + 1)
    with pytest.raises(ValueError, match="Split it"):
        model.process_prompt("long", ["text"], ["audio"])


def test_preset_voice_lookup(tmp_path):
    model = _make_model(voices_dir=tmp_path)
    (tmp_path / "amy.wav").write_bytes(b"")
    with pytest.raises(ValueError, match=r"presets: \['amy'\]"):
        model._preset_voice_path("bob")
    assert model._preset_voice_path("amy") == tmp_path / "amy.wav"
    # the file name other servers use for the same preset resolves too
    assert model._preset_voice_path("amy.wav") == tmp_path / "amy.wav"
    # but nothing outside the presets directory does
    (tmp_path.parent / "leak.wav").write_bytes(b"")
    with pytest.raises(ValueError, match="Unknown voice"):
        model._preset_voice_path("../leak")


# ---------------------------------------------------------------------------
# generation knobs and per-request resources
# ---------------------------------------------------------------------------


def test_generation_kwargs_defaults_and_turbo_guards():
    model = _make_model()
    knobs = model.resolve_generation_kwargs({})
    assert knobs["cfg_weight"] == 0.5 and knobs["exaggeration"] == 0.5
    assert knobs["min_p"] == 0.05 and knobs["repetition_penalty"] == 1.2
    assert knobs["max_new_tokens"] == 1000 and knobs["n_cfm_timesteps"] == 10
    assert model.get_max_output_tokens(max_output_tokens=42) == 42
    with pytest.raises(ValueError, match=r"max_output_tokens=5000 is outside \[1, 4096\]"):
        model.resolve_generation_kwargs({"max_output_tokens": 5000})

    configs = model.get_request_resource_configs([], [], {"cfg_weight": 0.3, "temperature": 0.5, "seed": 1})
    assert configs[T3_SAMPLER].temperature == 0.5
    assert configs[T3_SAMPLER].repetition_penalty == 1.2
    # the labels a request opens are the ones its layout names
    assert configs.keys() == {T3_SAMPLER}

    turbo = _make_model("turbo")
    knobs = turbo.resolve_generation_kwargs({"cfg_weight": 0, "exaggeration": 0.0, "min_p": 0})
    assert knobs["cfg_weight"] == 0.0 and knobs["exaggeration"] == 0.0 and knobs["min_p"] == 0.0
    for name, value in (("cfg_weight", 0.5), ("exaggeration", 0.7), ("min_p", 0.1)):
        with pytest.raises(ValueError, match=f"Chatterbox-Turbo has no {name}"):
            turbo.resolve_generation_kwargs({name: value})
    assert knobs["top_k"] == 1000 and knobs["top_p"] == 0.95


# Each of these hung a request for 600 s, failed its whole batch, or was
# served as a 200 with the wrong audio before the knobs were checked
@pytest.mark.parametrize("knobs,message", [
    ({"max_output_tokens": 0}, r"max_output_tokens=0 is outside"),
    ({"max_output_tokens": -5}, r"max_output_tokens=-5 is outside"),
    ({"max_output_tokens": 4097}, r"max_output_tokens=4097 is outside"),
    ({"max_output_tokens": "abc"}, "max_output_tokens must be an integer"),
    ({"max_output_tokens": 12.7}, "max_output_tokens must be an integer"),
    ({"top_p": 0}, r"top_p must be in \(0, 1\]"),
    ({"penalize_prompt": "no"}, "penalize_prompt must be true or false"),
    ({"temperature": -1}, r"temperature=-1.0 is outside"),
    ({"temperature": float("nan")}, "temperature must be a finite number"),
    ({"cfg_weight": 10**400}, "cfg_weight must be a finite number"),  # past float64: not an OverflowError
    # finite in float64 but past fp32 / int32, which fails the sampler for the whole batch
    ({"temperature": 1e39}, r"temperature=1e\+39 is outside \[0.0, 5.0\]"),
    ({"repetition_penalty": 1e39}, r"repetition_penalty=1e\+39 is outside"),
    ({"repetition_penalty": 1e-39}, r"repetition_penalty=1e-39 is outside \[1e-05, 2.0\]"),
    ({"cfg_weight": 1.5}, r"cfg_weight=1.5 is outside \[0.0, 1.0\]"),
    ({"exaggeration": 1e39}, r"exaggeration=1e\+39 is outside \[0.0, 2.0\]"),
    ({"top_p": 1.5}, r"top_p=1.5 is outside"),
    ({"top_k": -3}, r"top_k=-3 is outside"),
    ({"min_p": 2.0}, r"min_p=2.0 is outside"),
    ({"min_p": -0.5}, r"min_p=-0.5 is outside"),
    ({"repetition_penalty": 0}, r"repetition_penalty=0.0 is outside \[1e-05"),
    ({"repetition_penalty": -1}, "repetition_penalty=-1.0 is outside"),
    ({"cfg_weight": "x"}, "cfg_weight must be a finite number"),
    ({"cfg_weight": -1}, "cfg_weight=-1.0 is outside"),
    ({"cfg_weight": float("nan")}, "cfg_weight must be a finite number"),
    ({"exaggeration": float("nan")}, "exaggeration must be a finite number"),
    ({"exaggeration": float("inf")}, "exaggeration must be a finite number"),
    ({"n_cfm_timesteps": 0}, r"n_cfm_timesteps=0 is outside"),
    ({"n_cfm_timesteps": -2}, r"n_cfm_timesteps=-2 is outside"),
    ({"n_cfm_timesteps": 101}, r"n_cfm_timesteps=101 is outside \[1, 100\]"),
    ({"watermark": "false"}, "watermark must be true or false"),
    ({"ignore_eos": 1}, "ignore_eos must be true or false"),
    ({"seed": 2**63}, "seed=.* is outside"),
    ({"seed": -(2**63) - 1}, "seed=.* is outside"),
    ({"seed": True}, "seed must be an integer"),
    ({"temperature": True}, "temperature must be a finite number"),
])
def test_generation_kwargs_reject_bad_values(knobs, message):
    for variant in ("chatterbox", "turbo"):
        with pytest.raises(ValueError, match=message):
            _make_model(variant).resolve_generation_kwargs(knobs)
    # preprocessing checks them too, so the client gets a 400 before the conductor sees them
    with pytest.raises(ValueError, match=message):
        _make_model().process_prompt("hello", ["text"], ["audio"], **knobs)


def test_generation_kwargs_accept_boundary_values():
    model = _make_model()
    knobs = model.resolve_generation_kwargs({
        "max_output_tokens": 1, "temperature": 0, "top_p": 1, "top_k": 0, "min_p": 1,
        "cfg_weight": 0, "exaggeration": 0, "n_cfm_timesteps": 100, "seed": 0,
        "watermark": False, "ignore_eos": True,
    })
    assert knobs["max_new_tokens"] == 1 and isinstance(knobs["max_new_tokens"], int)
    assert knobs["temperature"] == 0.0 and knobs["n_cfm_timesteps"] == 100
    assert knobs["watermark"] is False and knobs["ignore_eos"] is True
    assert model.resolve_generation_kwargs({"max_output_tokens": 4096})["max_new_tokens"] == 4096
    top = model.resolve_generation_kwargs({
        "temperature": 5, "repetition_penalty": 2, "cfg_weight": 1, "exaggeration": 2,
        "top_k": model.config.t3.speech_vocab_size,
    })
    assert (top["temperature"], top["repetition_penalty"]) == (5.0, 2.0)
    assert (top["cfg_weight"], top["exaggeration"]) == (1.0, 2.0)
    # the conductor's seed is any int64
    for seed in (2**63 - 1, -1, -(2**63)):
        model.resolve_generation_kwargs({"seed": seed})
    # a vanishing temperature reaches the engine, which samples it greedily
    assert model.resolve_generation_kwargs({"temperature": 1e-39})["temperature"] == 1e-39
    # a top_k of the whole vocab or more is off, the same as 0
    vocab = model.config.t3.speech_vocab_size
    top_ks = [model.resolve_generation_kwargs({"top_k": k})["top_k"] for k in (vocab - 1, vocab, 2**31)]
    assert top_ks == [vocab - 1, 0, 0]
    # other request fields ride along in the same kwargs and are left alone
    out = model.process_prompt("hello", ["text"], ["audio"], voice="default", language_id=None, seed=7)
    assert set(out.new_input_tensors) == {TEXT_INPUTS}


def test_max_new_tokens_limit_bounds_requests_and_the_default():
    model = _make_model()
    model.config.max_new_tokens_limit = 1000
    assert model.resolve_generation_kwargs({"max_output_tokens": 1000})["max_new_tokens"] == 1000
    with pytest.raises(ValueError, match="over this deployment's limit of 1000"):
        model.resolve_generation_kwargs({"max_output_tokens": 1001})
    with pytest.raises(ValueError, match="over this deployment's limit"):
        model.process_prompt("hello", ["text"], ["audio"], max_output_tokens=4096)
    # a limit under the default lowers the default instead of refusing every request
    model.config.max_new_tokens_limit = 300
    assert model.resolve_generation_kwargs({})["max_new_tokens"] == 300
    assert model.get_max_output_tokens() == 300


@pytest.mark.parametrize("name", ["chatterbox", "chatterbox_multilingual", "chatterbox_turbo"])
def test_shipped_yaml_fits_its_request_cap_in_the_kv_pool(name, caplog):
    path = Path(__file__).parents[2] / "configs" / f"{name}.yaml"
    cfg = yaml.safe_load(path.read_text())
    model = _make_model(name)
    model.config.max_new_tokens_limit = cfg["model_kwargs"]["max_new_tokens_limit"]
    model.validate_config_yaml(cfg, str(path))
    # every request at the T3 table's 4096 tokens would not fit
    model.config.max_new_tokens_limit = None
    with pytest.raises(ValueError, match="raise max_num_pages, or lower max_concurrent_requests or the tokens a "
                                         "request may hold"):
        model.validate_config_yaml(cfg, str(path))
    # without a cap nothing bounds the pool: started, with a warning
    model.validate_config_yaml({k: v for k, v in cfg.items() if k != "max_concurrent_requests"}, str(path))
    assert "sets no max_concurrent_requests" in caplog.text


def test_a_cap_past_the_s3gen_streams_slots_is_refused():
    """A request holds its S3Gen stream's slot until it is torn down. Past the pool's slots, a chunk step's admit
    waits for a slot where the conductor would have queued the request."""
    path = Path(__file__).parents[2] / "configs" / "chatterbox.yaml"
    cfg = yaml.safe_load(path.read_text())
    model = _make_model()
    model.config.max_new_tokens_limit = cfg["model_kwargs"]["max_new_tokens_limit"]
    cap = cfg["max_concurrent_requests"]
    cfg["resources"][S3GEN_STREAM] = {"max_slots": cap}
    with pytest.raises(ValueError, match=rf"need {cap} slots of resources\.{S3GEN_STREAM} .* leaves {cap - 1} of its"):
        model.validate_config_yaml(cfg, str(path))
    cfg["resources"][S3GEN_STREAM] = {"max_slots": cap + 1}
    model.validate_config_yaml(cfg, str(path))


def _fits(model, cap: int, max_num_pages: int) -> bool:
    cfg = {"max_concurrent_requests": cap, "resources": {"t3_kv": {"page_size": 64, "max_num_pages": max_num_pages}}}
    try:
        model.validate_config_yaml(cfg, "x.yaml")
    except ValueError as error:
        assert f"need {max_num_pages + 1} pages" in str(error)
        return False
    return True


def test_kv_fit_counts_the_requests_and_the_sink_page():
    # 25 pages for each of the two CFG streams of 30 requests, and the sink page
    model = _make_model()
    model.config.max_new_tokens_limit = 1000
    assert _fits(model, 30, 1501) and not _fits(model, 30, 1500)
    # one stream of 30 pages for each of 50 requests
    turbo = _make_model("turbo")
    turbo.config.max_new_tokens_limit = 1000
    assert _fits(turbo, 50, 1501) and not _fits(turbo, 50, 1500)
    # T3 repeats the speech BOS, so 34 + 512 + 2 + 989 tokens take a 25th page
    model.config.max_new_tokens_limit = 989
    assert not _fits(model, 30, 1500)


# ---------------------------------------------------------------------------
# walk plan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("voice", [False, True])
def test_the_plan_picks_the_voice_walks_and_carries_each_partitions_knobs(voice):
    model = _make_model()
    signals = {name: [SimpleNamespace(name=name)] for name in (TEXT_INPUTS, *((REF_AUDIO, VOICE_KEY) * voice))}
    inputs = ["text", "audio"] if voice else ["text"]
    t3 = model.walk_plan("T3", inputs, ["audio"], signals, {"cfg_weight": 0.4})
    assert [(step.walk, dict(step.bind)) for step in t3] == [
        ("prefill_voice" if voice else "prefill", {}), ("decode", {PREV_TOKEN: SPEECH_TOKENS}),
    ]
    assert all(step.step_metadata == {"cfg_weight": 0.4, "exaggeration": 0.5, "min_p": 0.05} for step in t3)
    (s3,) = model.walk_plan("S3Gen", inputs, ["audio"], signals, {})
    assert s3.walk == ("s3gen_chunk_voice" if voice else "s3gen_chunk")
    assert s3.step_metadata == {"n_cfm_timesteps": 10, "watermark": True}


def test_t3_dtype_switch():
    from mstar.model.chatterbox.chatterbox_model import _parse_dtype

    model = _make_model()
    assert model.get_node_precision("T3") == NodePrecision(torch.bfloat16, autocast=False)
    assert model.get_node_precision("voice_encoder") == NodePrecision(torch.float32, autocast=False)
    assert model.get_node_precision("s3gen") == NodePrecision(None, autocast=False)
    assert _parse_dtype("float32") == torch.float32 and _parse_dtype("bf16") == torch.bfloat16
    with pytest.raises(ValueError, match="t3_dtype"):
        _parse_dtype("int8")
    # float32 would size the KV cache and plan the paged attention in fp32,
    # which FlashInfer cannot run: refused up front with a clear message
    with pytest.raises(ValueError, match="cannot be served"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", t3_dtype="float32")
    assert ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", t3_dtype="float16",
    ).get_node_precision("T3").param_dtype == torch.float16


# ---------------------------------------------------------------------------
# T3 submodule: step declaration, packing, batching, captures (no weights)
# ---------------------------------------------------------------------------


class _TinyT3(torch.nn.Module):
    """Stands in for T3Model: embedding tables and the methods the submodule calls."""

    def __init__(self, config: T3Config, dim: int = 8):
        super().__init__()
        self.config = config
        self.speech_emb = torch.nn.Embedding(config.speech_vocab_size, dim)
        self.speech_pos_emb = torch.nn.Embedding(config.speech_pos_table_size, dim)
        self.text_emb = torch.nn.Embedding(config.text_vocab_size, dim)

    def conditioning(self, speaker_emb, prompt_tokens, emotion_adv):
        return torch.zeros(1, self.config.cond_len, self.speech_emb.embedding_dim)

    def build_prefill_embeds(self, cond_emb, text_ids, *, uncond=False):
        text = torch.zeros_like(self.text_emb(text_ids)) if uncond else self.text_emb(text_ids)
        bos = self.speech_emb(torch.tensor([self.config.start_speech_token]))
        parts = [cond_emb, text, bos] + ([bos] if self.config.duplicate_bos_in_prefill else [])
        return torch.cat(parts)

    def embed_speech(self, ids, position):
        return self.speech_emb(ids) + self.speech_pos_emb.weight[position]


class _StubResource:
    """Stands in for a built resource the T3 handles hold."""

    def layer_view(self, i):
        return torch.empty(0)


def _t3_submodule(variant="chatterbox"):
    model = _make_model(variant)
    voice = BuiltinT3Voice(
        speaker_emb=torch.zeros(256), prompt_tokens=torch.zeros(3, dtype=torch.long),
    )
    sub = T3Submodule(_TinyT3(model.config.t3), model.config, builtin_voice=voice)
    resources = {spec.resource_key: _StubResource() for spec in node_resources(model)}
    sub.bind_node_state(node_handles(model, "T3", resources))
    return sub


def _fwd_info(rid, cfg_weight=0.5, temperature=0.8, max_new=1000):
    # the wire id differs from the handle, so state keyed by the wrong one shows
    return SimpleNamespace(
        request_id=f"wire-{rid}", rid_handle=rid,
        step_metadata={"cfg_weight": cfg_weight, "exaggeration": 0.5, "min_p": 0.05},
        resource_configs={T3_SAMPLER: SimpleNamespace(temperature=temperature, ignore_eos=False)},
        max_tokens=max_new, random_seed=0,
    )


def test_t3_prefill_inputs_and_cfg_step_declaration():
    sub = _t3_submodule()
    inputs = [
        sub.prepare_inputs("prefill", _fwd_info("a"), {TEXT_INPUTS: [torch.tensor([255, 5, 6, 0])]}),
        sub.prepare_inputs("prefill", _fwd_info("b"), {TEXT_INPUTS: [torch.tensor([255, 7, 0])]}),
    ]
    cond_len = sub.t3.cond_len
    assert inputs[0].input_seq_len == cond_len + 4 + 2  # cond | text | BOS BOS
    assert inputs[1].input_seq_len == cond_len + 3 + 2
    assert inputs[0].resource_step_info is True
    assert inputs[0].tensor_inputs["uncond_embeds"].shape == inputs[0].input_embeds.shape

    batch = ExecutingBatch(
        node_name="T3", step_context=_step_context("prefill", ["a", "b"]),
        per_request_input_tensors={}, per_request_info={},
    )
    assert sub.can_batch(batch, inputs)
    packed = sub.preprocess("prefill", ModelInputsFromEngine(request_ids=["a", "b"], per_request_info={}), inputs)
    total = inputs[0].input_seq_len + inputs[1].input_seq_len
    assert packed["input_embeds"].shape[0] == 2 * total  # main rows then uncond rows
    assert packed["requires_cfg"] is True
    assert packed["cfg_weight"].tolist() == [[0.5], [0.5]]
    # sampling knobs are the sampler resource's, not forward inputs
    assert set(packed) == {"input_embeds", "requires_cfg", "cfg_weight"}

    step = engine_step(sub, graph_walk="prefill", request_ids=["a", "b"], inputs=inputs)
    assert step.cg_key_info is True
    labels = [(s.request_id, s.label, s.span) for s in step.segments]
    assert labels == [
        ("a", COND_LABEL, inputs[0].input_seq_len), ("b", COND_LABEL, inputs[1].input_seq_len),
        ("a", UNCOND_LABEL, inputs[0].input_seq_len), ("b", UNCOND_LABEL, inputs[1].input_seq_len),
    ]
    assert step.steps[T3_KV].combined_labels == {(COND_LABEL, UNCOND_LABEL): "main+uncond"}
    assert step.steps[T3_ATTN].causal is True
    assert set(step.steps) == {T3_KV, T3_ATTN, T3_POS, T3_SAMPLER}
    tracked = step.steps[T3_SAMPLER].prefill_tracked_tokens
    assert tracked["a"].tolist() == [sub.t3.start_speech_token]


def test_t3_decode_inputs_track_speech_positions_and_no_cfg_is_single_stream():
    sub = _t3_submodule()
    info = _fwd_info("a", cfg_weight=0.0)

    def decode(token, iteration):
        loop = InputMetadata(dynamic_loop_iter_counts={"decode_loop": iteration})
        return sub.prepare_inputs("decode", info, {PREV_TOKEN: [torch.tensor([token])]}, input_metadata=loop)

    d1 = decode(17, 0)
    d2 = decode(18, 1)
    assert d1.input_seq_len == 1 and d1.resource_step_info is False
    expected = sub.model.speech_emb(torch.tensor([18])) + sub.model.speech_pos_emb(torch.tensor([2]))
    assert torch.allclose(d2.input_embeds, expected)
    with pytest.raises(ValueError, match="past the T3 table"):
        decode(18, sub.t3.speech_pos_table_size - 1)

    step = engine_step(sub, graph_walk="decode", request_ids=["a"], inputs=[d1])
    assert step.cg_key_info is False and step.steps[T3_KV].combined_labels == {}
    assert [(s.label, s.span) for s in step.segments] == [(COND_LABEL, 1)]
    assert step.steps[T3_SAMPLER].prefill_tracked_tokens == {}

    packed = sub.preprocess("decode", ModelInputsFromEngine(request_ids=["a"], per_request_info={}), [d1])
    assert packed["input_embeds"].shape == (1, 8) and packed["requires_cfg"] is False


def test_t3_batches_only_one_guidance_mode_and_captures_both():
    sub = _t3_submodule()
    on = sub.prepare_inputs("prefill", _fwd_info("a", cfg_weight=0.5), {TEXT_INPUTS: [torch.tensor([255, 0])]})
    off = sub.prepare_inputs("prefill", _fwd_info("b", cfg_weight=0.0), {TEXT_INPUTS: [torch.tensor([255, 0])]})
    batch = ExecutingBatch(
        node_name="T3", step_context=_step_context("prefill", ["a", "b"]),
        per_request_input_tensors={}, per_request_info={},
    )
    assert not sub.can_batch(batch, [on, off])
    assert sub.can_batch(batch, [on, on])
    assert sub.cg_key_info("decode", {"a": _fwd_info("a", 0.5), "b": _fwd_info("b", 0.5)}) is True
    assert sub.cg_key_info("decode", {"a": _fwd_info("a", 0.5), "b": _fwd_info("b", 0.0)}) is None
    # the engine passes the batch's input metadata too
    assert sub.cg_key_info("decode", {"a": _fwd_info("a", 0.5)}, per_request_input_metadata={}) is True

    configs = sub.get_accelerator_graph_configs(torch.device("cpu"))
    batched = [c for c in configs if isinstance(c, BatchedAcceleratorGraphConfig)]
    keys = {c.additional_key_info: c for c in batched}
    assert set(keys) == {True, False}
    assert keys[True].total_tokens_multiplier == 2 and keys[False].total_tokens_multiplier == 1
    assert keys[True].single_request_inputs.resource_step_info is True
    assert keys[True].capture_batch_sizes == [1, 2, 4, 8, 16, 32]
    assert all(c.capture_graph_walk == "decode" for c in batched)

    turbo = _t3_submodule("turbo")
    turbo_cfgs = [
        c for c in turbo.get_accelerator_graph_configs(torch.device("cpu"))
        if isinstance(c, BatchedAcceleratorGraphConfig)
    ]
    assert [c.additional_key_info for c in turbo_cfgs] == [False]
    assert turbo.cg_key_info("decode", {"a": _fwd_info("a", 0.5)}) is False


def test_t3_prefill_is_captured_as_packed_graphs_for_both_guidance_modes():
    """Prefill replays packed captures (token buckets x small batch sizes) under
    both prefill walks; the stand-in inputs carry the guidance branch's second
    embedding row set like ``prepare_inputs`` does. The knob turns it off."""
    sub = _t3_submodule()
    packed = [
        c for c in sub.get_accelerator_graph_configs(torch.device("cpu"))
        if isinstance(c, PackedAcceleratorGraphConfig)
    ]
    assert {c.additional_key_info for c in packed} == {True, False}
    for cfg in packed:
        assert cfg.capture_graph_walk == "prefill"
        assert cfg.replay_graph_walks == ["prefill", "prefill_voice"]
        assert cfg.capture_token_lengths == {1: T3Submodule.PREFILL_TOKEN_BUCKETS}
        assert cfg.capture_batch_sizes == T3Submodule.PREFILL_CAPTURE_BATCH_SIZES == [1, 2, 4, 8]
        assert cfg.caps_eager_batch_size is False and cfg.compile is False
        # the combined cond + uncond plan carries twice the input tokens
        assert cfg.total_tokens_multiplier == (2 if cfg.additional_key_info else 1)
        assert cfg.get_total_tokens(1) == [n * cfg.total_tokens_multiplier for n in T3Submodule.PREFILL_TOKEN_BUCKETS]
        stand_in = cfg.make_node_input(7)
        assert stand_in.input_seq_len == 7
        assert stand_in.input_embeds.shape == (7, sub.t3.hidden_size)
        assert stand_in.resource_step_info is cfg.additional_key_info
        assert ("uncond_embeds" in stand_in.tensor_inputs) is cfg.additional_key_info
        assert float(stand_in.tensor_inputs["cfg_weight"]) == (0.5 if cfg.additional_key_info else 0.0)
    prefill = ExecutingBatch(
        node_name="T3", step_context=_step_context("prefill_voice", ["a"]),
        per_request_input_tensors={}, per_request_info={},
    )
    inputs = [sub.prepare_inputs("prefill", _fwd_info("a"), {TEXT_INPUTS: [torch.tensor([255, 0])]})]
    assert sub.can_use_accelerator_graphs(prefill, inputs)

    sub.config.t3_prefill_graphs = False
    assert not any(
        isinstance(c, PackedAcceleratorGraphConfig)
        for c in sub.get_accelerator_graph_configs(torch.device("cpu"))
    )
    assert not sub.can_use_accelerator_graphs(prefill, inputs)


def test_sampler_min_p_goes_through_the_resource():
    """The reference applies min_p after the penalty and temperature; that
    order only exists inside the sampler, so the knob rides the request's
    SamplingReqConfig and the T3 node declares the capability."""
    model = _make_model()
    assert model.get_request_resource_configs([], [], {"seed": 1})[T3_SAMPLER].min_p == 0.05
    assert _sampler_spec(model).enable_min_p is True
    turbo = _make_model("turbo")
    assert turbo.get_request_resource_configs([], [], {"seed": 1})[T3_SAMPLER].min_p == 0.0
    with pytest.raises(ValueError, match="Chatterbox-Turbo has no min_p"):
        turbo.get_request_resource_configs([], [], {"min_p": 0.1, "seed": 1})
    assert _sampler_spec(turbo).enable_min_p is False


def test_t3_stop_on_eos():
    sub = _t3_submodule()
    info = _fwd_info("a", max_new=3)
    sub.prepare_inputs("prefill", info, {TEXT_INPUTS: [torch.tensor([255, 0])]})
    info.graph_walk = "decode"
    out = {SPEECH_TOKENS: [torch.tensor([12])]}
    sub.postprocess("a", info, out)
    assert torch.equal(out[PREV_TOKEN][0], out[SPEECH_TOKENS][0])
    assert sub.check_stop("a", info, out) == set()
    eos = {SPEECH_TOKENS: [torch.tensor([sub.t3.stop_speech_token])]}
    sub.postprocess("a", info, eos)
    assert sub.check_stop("a", info, eos) == {"decode_loop"}
    info.resource_configs[T3_SAMPLER].ignore_eos = True
    assert sub.check_stop("a", info, eos) == set()
    sub.postprocess("a", info, out)
    # 3 generated of max_new 3: the budget is the loop cap's to end
    assert sub.check_stop("a", info, out) == set()
    sub.cleanup_request("a")
    # a stop token at prefill ends the partition: there is no decode loop yet
    prefill = SimpleNamespace(**{**vars(_fwd_info("b")), "graph_walk": "prefill"})
    assert sub.check_stop("b", prefill, eos) == {END_PARTITION}
    sub.cleanup_request("b")
    assert not sub.request_states


# ---------------------------------------------------------------------------
# S3Gen submodule: token filtering, references, voice cache
# ---------------------------------------------------------------------------


class _FakeS3Gen(torch.nn.Module):
    """Frame bookkeeping of the real S3Gen without its network: one token is
    two mel frames, one frame 480 samples; the mel carries the token id so the
    tests can see which frames a chunk re-synthesised."""

    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls = []
        self.rows_calls = []
        self.buckets = []
        self.vocoder = SimpleNamespace(m_source=SimpleNamespace(draw_noise=lambda *args: None))

    def draw_noise(self, batch, prompt_len, gen_len, generator):
        return torch.zeros(batch, 80, prompt_len + gen_len)

    def tokens_to_mel(self, tokens, lens, ref, *, n_timesteps, generator=None, noise=None, finalize=True):
        self.calls.append(("mel", tokens.shape, int(lens[0]), n_timesteps, ref, finalize, noise is not None))
        frames = tokens.repeat_interleave(2, dim=1).float()[:, None]  # [1, 1, 2L]
        if not finalize:
            frames = frames[:, :, :-6]
        return frames.expand(-1, 80, -1).clone()

    def tokens_to_mel_rows(self, rows, *, n_timesteps, frame_bucket=0, encoder=None, solve=None):
        del encoder, solve  # the node's region replays; `_FlowS3Gen` runs them
        self.buckets.append(frame_bucket)
        mels = [
            self.tokens_to_mel(
                row.tokens[None], torch.tensor([row.tokens.numel()]), row.ref, n_timesteps=n_timesteps,
                noise=row.noise, finalize=row.finalize,
            )
            for row in rows
        ]
        self.rows_calls.append(len(rows))  # kept apart so ``calls`` keeps its per-row order
        return mels

    def vocode(self, mel, *, generator=None, noise=None, cache_source=None, fade_in=True, spectrum=None):
        self.calls.append(("vocode", mel.shape[-1], cache_source is not None, fade_in))
        wav = mel[:, 0].repeat_interleave(480, dim=1) / 10000.0
        return wav, torch.ones(1, 1, wav.shape[-1])

    def mel_to_wav(self, mel, *, generator=None, fade_in=True):
        return self.vocode(mel, generator=generator, fade_in=fade_in)[0]


def _s3_info(seed=7, watermark=False, rid="r"):
    return SimpleNamespace(
        request_id=f"wire-{rid}", rid_handle=rid, random_seed=seed,
        step_metadata={"n_cfm_timesteps": 4, "watermark": watermark},
    )


def _fake_resources():
    """``test/chatterbox/fake_resources.py``, loaded by path as `test_cosyvoice3_model` loads it."""
    path = Path(__file__).resolve().parents[1] / "chatterbox" / "fake_resources.py"
    spec = importlib.util.spec_from_file_location("chatterbox_test_fake_resources", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAKES = _fake_resources()


def _bind_stream(sub: S3GenSubmodule) -> None:
    FAKES.FakeS3GenStream(sub)


def _s3_submodule(variant="chatterbox", fake=None, vocoder_buckets=(), builtin=None, **regions):
    """The S3Gen node over ``fake`` (a `_FakeS3Gen` by default) and the
    built-in voice ``builtin``, its regions ``vocoder_buckets`` and
    ``regions`` (``solve_buckets``, ``encoder_buckets``, ``graph_rows``)."""
    config = ChatterboxConfig.from_variant(variant)
    config.stream_context_tokens = 0  # these tests check the full-history bookkeeping
    if fake is None:
        fake = _FakeS3Gen()
    if builtin is None:
        builtin = SimpleNamespace(num_prompt_tokens=4)
    sub = S3GenSubmodule(
        fake, s3_tokenizer=None, config=config, builtin_voice=builtin, vocoder_buckets=vocoder_buckets, **regions,
    )
    _bind_stream(sub)
    return sub, fake


def _prepare(sub, inputs, rid="r", **kwargs):
    fields = sub.stream.host_fields
    if not fields.is_open(rid):
        fields.open(rid)
    return sub.prepare_inputs("s3gen_chunk", _s3_info(rid=rid), inputs, **kwargs)


_s3gen_step = FAKES.s3gen_step


def _run(sub, tokens, is_final=None, rid="r", edges=None, regions=None):
    """``tokens`` is every token the stream has delivered, as the left-context edge hands them over."""
    inputs = {SPEECH_TOKENS: [tokens] if tokens is not None else [], **(edges or {})}
    kwargs = {} if is_final is None else {"is_final_stream_chunk": is_final}
    prepared = _prepare(sub, inputs, rid=rid, **kwargs)
    return prepared, _s3gen_step(sub, {rid: prepared}, regions)[rid]


def _held(sub, rid="r"):
    return host(sub.stream, rid, "main", 0)


def test_s3gen_offline_chunk_filters_control_tokens_and_uses_builtin_voice():
    sub, fake = _s3_submodule()
    tokens = torch.tensor([[6561], [10], [20], [6562]])  # BOS, speech, speech, EOS
    prepared, pcm = _run(sub, tokens, is_final=True)
    plan = prepared.kwargs["plan"]
    assert plan.tokens.tolist() == [10, 20] and plan.is_final is True
    assert prepared.kwargs["ref"] is sub.builtin_voice
    assert prepared.kwargs["n_timesteps"] == 4 and prepared.kwargs["watermark"] is False
    assert pcm.dtype == torch.int16 and pcm.numel() == 2 * 2 * 480
    assert fake.calls[0][1:4] == ((1, 2), 2, 4) and fake.calls[0][5] is True


def test_s3gen_stop_token_does_not_end_the_stream():
    # ignore_eos decodes past the stop token; only the engine's flag ends the stream
    sub, _ = _s3_submodule()
    prepared, a = _run(sub, torch.tensor([[10], [6562]]), is_final=False)
    assert prepared.kwargs["plan"].is_final is False
    prepared, b = _run(sub, torch.tensor([[10], [6562], [6562]]))  # no flag at all
    assert prepared.kwargs["plan"].is_final is False
    prepared, c = _run(sub, torch.tensor([[10], [6562], [6562], [30], [40]]), is_final=True)
    assert prepared.kwargs["plan"].is_final is True
    # the speech after the stop tokens is vocoded: as much audio as 10, 30, 40 in one chunk
    whole, _ = _s3_submodule()
    _, ref = _run(whole, torch.tensor([[10], [30], [40]]), is_final=True)
    assert a.numel() + b.numel() + c.numel() == ref.numel() > 0


def test_s3gen_turbo_appends_silence_and_empty_input_yields_no_audio():
    sub, fake = _s3_submodule("turbo")
    prepared, pcm = _run(sub, torch.tensor([[5], [6562]]), is_final=True)
    assert fake.calls[0][1] == (1, 4)  # 5 + three silence tokens
    assert pcm.numel() == 4 * 2 * 480

    sub, fake = _s3_submodule("turbo")
    _, pcm = _run(sub, torch.tensor([[6562]]), is_final=True)
    assert pcm.numel() == 0 and fake.calls == []
    sub, fake = _s3_submodule("turbo")
    _, pcm = _run(sub, None, is_final=True)  # empty final flush
    assert pcm.numel() == 0


def test_s3gen_streaming_holds_back_lookahead_and_vocoder_tail():
    sub, fake = _s3_submodule()
    spf = 2 * 480  # samples per token
    tail = sub.cache_samples  # 8 frames x 480

    # chunk 1: 15 tokens, not final -> 12 tokens decoded, 8 frames held back
    prepared, pcm1 = _run(sub, torch.arange(1, 16)[:, None], is_final=False)
    assert pcm1.numel() == 12 * spf - tail
    mel_call, voc_call = fake.calls[-2], fake.calls[-1]
    assert mel_call[1] == (1, 15) and mel_call[5] is False and mel_call[6] is True  # noise field passed
    assert voc_call == ("vocode", 24, False, True)  # 24 new frames, no source cache, utterance fade-in
    assert _held(sub)["token_offset"] == 12
    # prompt frames + every token the request may still produce
    assert prepared.kwargs["plan"].noise.shape[-1] == 2 * (4 + ChatterboxConfig.chatterbox().t3.max_speech_tokens)

    # chunk 2: 25 more tokens (40 total), still not final -> tokens 12..37 new
    _, pcm2 = _run(sub, torch.arange(1, 41)[:, None], is_final=False)
    assert pcm2.numel() == (37 - 12) * spf  # tail re-emitted, new tail withheld
    mel_call, voc_call = fake.calls[-2], fake.calls[-1]
    assert mel_call[1] == (1, 40) and mel_call[5] is False
    assert voc_call == ("vocode", 8 + 25 * 2, True, False)  # cache frames + new, source continued, no fade-in
    assert _held(sub)["token_offset"] == 37

    # a small chunk still moves the look-ahead window: 2 more tokens decoded
    _, pcm3 = _run(sub, torch.arange(1, 43)[:, None], is_final=False)
    assert pcm3.numel() == (39 - 37) * spf
    assert _held(sub)["token_offset"] == 39

    # final flush with EOS: everything left (43 tokens total) is decoded
    history = torch.cat([torch.arange(1, 44), torch.tensor([6562])])[:, None]
    _, pcm4 = _run(sub, history, is_final=True)
    assert pcm4.numel() == (43 - 39) * spf + tail
    assert fake.calls[-2][1] == (1, 43) and fake.calls[-2][5] is True
    assert _held(sub)["done"]
    total = pcm1.numel() + pcm2.numel() + pcm3.numel() + pcm4.numel()
    assert total == 43 * spf

    # after the end, further chunks are ignored
    _, pcm5 = _run(sub, torch.cat([history, torch.tensor([[1]])]), is_final=True)
    assert pcm5.numel() == 0


def test_s3gen_streaming_final_flush_without_new_tokens_releases_the_tail():
    sub, fake = _s3_submodule()
    history = torch.arange(1, 21)[:, None]
    _, pcm1 = _run(sub, history, is_final=False)  # 17 decoded
    _, pcm2 = _run(sub, torch.cat([history, torch.tensor([[6562]])]), is_final=True)  # EOS only: 20 total, 3 new
    assert pcm1.numel() + pcm2.numel() == 20 * 2 * 480
    sub, fake = _s3_submodule()
    _run(sub, history, is_final=False)
    # engine says final but no new tokens arrive: the look-ahead tokens still finish
    _, pcm = _run(sub, history, is_final=True)
    assert pcm.numel() == 3 * 2 * 480 + sub.cache_samples


def test_s3gen_streaming_turbo_adds_silence_only_at_the_end():
    sub, fake = _s3_submodule("turbo")
    _run(sub, torch.arange(1, 21)[:, None], is_final=False)
    assert fake.calls[0][1] == (1, 20)
    _run(sub, torch.arange(1, 22)[:, None], is_final=True)
    assert fake.calls[-2][1] == (1, 24)  # 21 tokens + 3 silence, finalised once


def test_s3gen_reference_is_cached_per_voice_key():
    sub, _ = _s3_submodule()
    calls = []
    sub.condition = lambda wav: calls.append(wav.numel()) or SimpleNamespace(num_prompt_tokens=3)  # noqa: E731
    inputs = {
        SPEECH_TOKENS: [torch.tensor([[1]])], REF_AUDIO: [torch.zeros(2400)], VOICE_KEY: [torch.tensor([99])],
    }
    first = _prepare(sub, inputs)
    second = _prepare(sub, inputs)
    assert first.kwargs["ref"] is second.kwargs["ref"]
    assert calls == [2400]
    assert first.kwargs["plan"].is_final is False  # no flag, no EOS, tokens present


def test_voice_cache_is_lru():
    cache = VoiceCache(2)
    cache.put(1, "a")
    cache.put(2, "b")
    assert cache.get(1) == "a"
    cache.put(3, "c")
    assert cache.get(2) is None and cache.get(1) == "a" and cache.get(3) == "c"


def test_load_audio_decodes_with_soundfile_to_24k_mono(tmp_path):
    sf = pytest.importorskip("soundfile")
    sr = 16000
    t = torch.arange(sr) / sr
    stereo = torch.stack([torch.sin(2 * torch.pi * 440 * t), torch.zeros(sr)], dim=1)
    sf.write(str(tmp_path / "ref.wav"), stereo.numpy(), sr)

    loaded = _make_model().load_audio(str(tmp_path / "ref.wav"), "cpu")

    assert loaded.metadata == {"sample_rate": 24000, "num_channels": 1}
    assert loaded.data.dtype == torch.float32 and loaded.data.ndim == 1
    # one second of audio, resampled to 24 kHz and averaged to mono (half amplitude)
    assert abs(loaded.data.shape[0] - 24000) <= 1
    assert 0.4 < loaded.data.abs().max() < 0.55


def test_s3gen_batches_requests_into_one_flow_solve_and_matches_sequential():
    """Two streams advanced together give exactly the audio each gets alone,
    while their flow solves go through one rows call."""
    batched, fake_b = _s3_submodule()
    single, fake_s = _s3_submodule()
    # handle 0 is a real request
    chunks = {0: [torch.arange(1, 21), torch.arange(21, 41), torch.tensor([41, 42])],
              1: [torch.arange(101, 116), torch.arange(116, 131), torch.tensor([])]}
    finals = [False, False, True]

    def history(rid, step):
        return torch.cat(chunks[rid][: step + 1]).long()

    expected = {rid: [] for rid in chunks}
    for rid in chunks:
        for step, final in enumerate(finals):
            expected[rid].append(_run(single, history(rid, step), is_final=final, rid=rid)[1])

    got = {rid: [] for rid in chunks}
    for step, final in enumerate(finals):
        prepared = {
            rid: _prepare(batched, {SPEECH_TOKENS: [history(rid, step)]}, rid=rid, is_final_stream_chunk=final)
            for rid in chunks
        }
        assert batched.can_batch(None, list(prepared.values()))
        packed = batched.preprocess("s3gen_chunk", None, list(prepared.values()))
        assert packed["rid"] == [0, 1] and [plan.is_final for plan in packed["plan"]] == [final, final]
        for rid, pcm in _s3gen_step(batched, prepared).items():
            got[rid].append(pcm)

    for rid in chunks:
        for mine, theirs in zip(got[rid], expected[rid], strict=True):
            assert torch.equal(mine, theirs)
    # every step solves both streams in one padded batch (1's empty final
    # flush still finalises its three withheld look-ahead tokens)
    assert fake_b.rows_calls == [2, 2, 2]
    assert set(fake_s.rows_calls) == {1}


def test_s3gen_batching_is_bounded_and_single_requests_keep_the_plain_path():
    sub, _ = _s3_submodule()
    one = [_prepare(sub, {SPEECH_TOKENS: [torch.tensor([1, 2])]}, rid="a")]
    assert not sub.can_batch(None, one)
    assert set(sub.preprocess("s3gen_chunk", None, one)) >= {"rid", "plan", "ref"}
    many = one * (sub.MAX_BATCH_SIZE + 1)
    assert not sub.can_batch(None, many) and sub.can_batch(None, one * 2)


def test_materialize_checkpointed_refuses_modules_with_computed_buffers():
    """A meta build + to_empty() would hand back uninitialised memory for a
    buffer computed in __init__ (the GPU HiFT window came out as garbage that
    way); such modules must be built for real."""
    from mstar.engine.precision import NodePrecision
    from mstar.model.chatterbox.loader import materialize_checkpointed

    class WithWindow(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.register_buffer("window", torch.hann_window(16), persistent=False)

    with torch.device("meta"):
        bad = WithWindow()
        good = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match="window"):
        materialize_checkpointed(bad, NodePrecision(torch.float32), "cpu")
    assert materialize_checkpointed(good, NodePrecision(torch.float32), "cpu").weight.device.type == "cpu"


def test_s3gen_context_window_bounds_the_solve_and_keeps_the_frame_bookkeeping():
    """With ``stream_context_tokens`` the flow sees only the prompt plus the
    last settled tokens, but the emitted audio must be the same as the full
    history run (the fake decoder's mel depends on nothing but the token ids,
    so any bookkeeping slip shows up as different or missing frames)."""
    full, fake_full = _s3_submodule()
    windowed, fake_win = _s3_submodule()
    windowed.context_tokens = 10
    chunks = [torch.arange(1, 21), torch.arange(21, 41), torch.arange(41, 61), torch.tensor([61, 62])]
    finals = [False, False, False, True]

    histories = [torch.cat(chunks[: k + 1]) for k in range(len(chunks))]
    out_full = [_run(full, h, is_final=f)[1] for h, f in zip(histories, finals, strict=True)]
    out_win = [_run(windowed, h, is_final=f)[1] for h, f in zip(histories, finals, strict=True)]

    for a, b in zip(out_full, out_win, strict=True):
        assert torch.equal(a, b)
    full_lens = [c[1][1] for c in fake_full.calls if c[0] == "mel"]
    win_lens = [c[1][1] for c in fake_win.calls if c[0] == "mel"]
    # chunk 1 settles 17 tokens (20 - 3 look-ahead); chunk 2's solve keeps the
    # last 10 of them (tokens 7..39 = 33), chunk 3 likewise (27..59 = 33) and
    # the final one starts at 57 - 10 = 47 of 62 tokens
    assert full_lens == [20, 40, 60, 62]
    assert win_lens == [20, 33, 33, 15]


def test_streaming_and_compile_knobs_reach_the_config():
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox",
        stream_context_tokens=25, s3gen_compile=True,
    )
    assert model.config.stream_context_tokens == 25 and model.config.s3gen_compile is True
    assert model.config.s3gen_graphs is False  # compile replaces the graphs
    assert _make_model().config.s3gen_compile is False


def test_a_first_stream_chunk_shorter_than_the_vocoder_cache_is_refused():
    """Chunk 1 vocodes its tokens past the 3-token look-ahead, 2 mel frames each; under the 8-frame
    vocoder cache, chunk 2's crossfade read a short tail and every streamed request failed there."""
    with pytest.raises(ValueError, match="stream_first_chunk_tokens"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=6)
    ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=7)
    # the offline decode has no first chunk
    ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=1, stream_chunk_tokens=0,
    )


def test_graph_and_precision_knobs_reach_the_config():
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox",
        s3gen_graphs=True, s3gen_estimator_dtype="bfloat16", t3_prefill_graphs=False,
    )
    assert model.config.s3gen_graphs is True
    assert model.config.s3gen_frame_bucket == 64  # graphs need a bucket; 0 becomes the default one
    assert model._s3gen_estimator_dtype == torch.bfloat16
    assert model.config.t3_prefill_graphs is False
    with pytest.raises(ValueError, match="alternatives"):
        ChatterboxModel(
            model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graphs=True, s3gen_compile=True,
        )
    default = _make_model().config
    assert default.s3gen_graphs is True and default.s3gen_estimator_dtype == "float16"
    assert default.t3_prefill_graphs is True and default.s3gen_frame_bucket == 64
    # asking for the older compile path turns the graphs off instead of erroring
    compiled = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_compile=True)
    assert compiled.config.s3gen_compile is True and compiled.config.s3gen_graphs is False
    plain = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graphs=False)
    assert plain.config.s3gen_graphs is False and plain.config.s3gen_frame_bucket == 64


def _hift(seed: int = 0, voiced: bool = False) -> HiFTGenerator:
    """Chatterbox's HiFT at its real size, random weights, float64 (so the
    padded and exact paths compare to rounding), its exp head kept in range.
    Its random f0 is far under the voicing threshold, which turns the sine
    source off; ``voiced`` lifts it to about 150 Hz, so the source depends on
    the f0 predictor's every frame."""
    torch.manual_seed(seed)
    hift = HiFTGenerator(S3GenHiFTConfig()).double().eval()
    with torch.no_grad():
        for p in hift.parameters():
            p.mul_(0.5)
        if voiced:
            hift.f0_predictor.classifier.weight.mul_(1000)
            hift.f0_predictor.classifier.bias.fill_(150)
    return hift


def _s3gen_regions(sub: S3GenSubmodule, drop=()) -> dict:
    """The S3Gen node's regions as the engine captures them, at each one's row
    counts, on CPU (``_captured_on_cpu``: the real runner, with a "graph" whose
    replay re-runs the region), but those ``drop`` names, which a capture plan
    left out. Each runner counts its replays in ``calls``. As the engine, no
    autograd on the node (each region's outputs would keep its forward's
    activations, gigabytes at this HiFT's size)."""
    from test_fastconformer import _captured_on_cpu

    sub.requires_grad_(False)
    configs = sub.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)
    return {
        label: _captured_on_cpu(config, label, bs=tuple(config.capture_batch_sizes), node=sub)
        for label, config in configs.items() if label not in drop
    }


def _spy_spectrum(hift: HiFTGenerator) -> list[tuple[int, bool, bool]]:
    """Every call of ``hift.spectrum`` from now on, eager or in a region:
    ``(mel frames, padded and masked (given ``frames``), with the held-back excitation)``."""
    calls, spectrum = [], hift.spectrum

    def spy(mel, phase, harmonic, cache, frames=None):
        calls.append((mel.shape[-1], frames is not None, cache is not None))
        return spectrum(mel, phase, harmonic, cache, frames)

    hift.spectrum = spy
    return calls


def _vocoder_inputs(hift: HiFTGenerator, frames: int, cache: bool, seed: int):
    g = torch.Generator().manual_seed(seed)
    mel = (torch.randn(1, 80, frames, generator=g, dtype=torch.float64) - 5) / 2
    noise = hift.m_source.draw_noise(1, frames * hift.upsample_factor, torch.float64, "cpu", g)
    tail = torch.randn(1, 1, 8 * hift.upsample_factor, generator=g, dtype=torch.float64) if cache else None
    return mel, noise.phase, noise.harmonic, tail


@pytest.mark.parametrize("step", [16, 64])
@pytest.mark.parametrize("voiced", [False, True], ids=["unvoiced", "voiced"])
@pytest.mark.parametrize("frames,cache", [(9, False), (9, True), (37, True), (61, True), (130, False)])
def test_a_padded_vocoder_call_is_the_exact_length_one(frames, cache, voiced, step):
    """HiFT over a mel padded to its bucket, told its valid frames, gives the
    exact-length spectrum, source and waveform: every conv output is masked
    past the valid length and the source's STFT reflects at its true end, so
    nothing the padding holds reaches the valid frames (the padding is filled
    with noise here, not zeros, to show its values don't matter)."""
    hift = _hift(voiced=voiced)
    mel, phase, harmonic, tail = _vocoder_inputs(hift, frames, cache, seed=frames)
    with torch.no_grad():
        exact = hift.spectrum(mel, phase, harmonic, tail)
        bucket = vocoder_bucket(frames, step)  # up to 62 frames of padding at 64 (130 -> 192)
        assert bucket > frames
        g = torch.Generator().manual_seed(1)
        pad = bucket - frames
        padded_mel = torch.cat([mel, torch.randn(1, 80, pad, generator=g, dtype=mel.dtype)], dim=-1)
        padded_harmonic = torch.cat(
            [harmonic, torch.randn(1, harmonic.shape[1], pad * hift.upsample_factor, generator=g, dtype=mel.dtype)],
            dim=-1,
        )
        got = hift.spectrum(padded_mel, phase, padded_harmonic, tail, torch.tensor([frames]))
        spectrum_frames = exact[0].shape[-1]
        assert spectrum_frames == frames * 120 + 1
        for name, want, have in zip(("magnitude", "phase", "source"), exact, got, strict=True):
            have = have[..., : want.shape[-1]]
            assert torch.allclose(have, want, rtol=1e-9, atol=1e-9), (name, (have - want).abs().max().item())
        wav = hift.waveform(got[0][..., :spectrum_frames], got[1][..., :spectrum_frames])
        assert torch.allclose(wav, hift.waveform(exact[0], exact[1]), rtol=1e-9, atol=1e-9)


def test_the_vocoder_regions_replay_a_bucket_for_every_length_in_it():
    """Lengths that share a bucket replay its region, and each replay, trimmed,
    is that length's exact vocoder output; a call with the held-back
    excitation replays a region captured with it."""
    hift = _hift()
    buckets = [(frames, cached) for frames in (16, 32, 48) for cached in (False, True)]
    sub, _ = _s3_submodule(fake=_HiFTS3Gen(hift), vocoder_buckets=buckets)
    regions = _s3gen_regions(sub)
    calls = _spy_spectrum(hift)
    with torch.no_grad():
        for i, (frames, cache) in enumerate([(19, False), (30, False), (21, True), (32, True)]):
            mel, phase, harmonic, tail = _vocoder_inputs(hift, frames, cache, seed=i)
            got = sub._vocoder_spectrum(regions, mel, phase, harmonic, tail)
            want = hift.spectrum(mel, phase, harmonic, tail)
            for have, ref in zip(got, want, strict=True):
                assert have.shape == ref.shape
                assert torch.allclose(have, ref, rtol=1e-9, atol=1e-9)
    # 19 and 30 frames replay the 32-frame region, not the 48, and so do 21 and 32 with the excitation; each padded
    assert {label: runner.calls for label, runner in regions.items() if runner.calls} == {
        vocoder_region(32, True): 2, vocoder_region(32, False): 2,
    }
    replays = [call for call in calls if call[1]]
    assert replays == [(32, True, False)] * 2 + [(32, True, True)] * 2


def test_a_vocoder_call_no_captured_region_holds_runs_eagerly_at_its_own_length():
    """A call past the largest bucket (a long unstreamed utterance), one with
    the held-back excitation where no region has it, and any call on a node
    with no regions (a device without graphs, or the vocoder's stage off) run
    the vocoder eagerly at their own length. A bucket whose region the capture
    plan left out, or which has no graph, passes the call on to the next
    larger region, as CosyVoice3's HiFT does."""
    hift = _hift()
    sub, _ = _s3_submodule(fake=_HiFTS3Gen(hift), vocoder_buckets=[(16, False), (32, False), (48, False)])
    regions = _s3gen_regions(sub, drop={vocoder_region(16, False)})
    calls = _spy_spectrum(hift)
    with torch.no_grad():
        for frames, cache, held in ((49, False, regions), (10, True, regions), (10, False, {}), (10, False, regions)):
            sub._vocoder_spectrum(held, *_vocoder_inputs(hift, frames, cache, seed=frames))
        assert calls == [(49, False, False), (10, False, True), (10, False, False), (32, True, False)]
        regions[vocoder_region(32, False)].can_run = lambda batch_size, total_tokens=None: False
        sub._vocoder_spectrum(regions, *_vocoder_inputs(hift, 10, False, seed=1))
    assert calls[-1] == (48, True, False)
    assert [runner.calls for runner in regions.values()] == [1, 1]


def test_spectrum_refuses_a_padded_mel_with_a_non_causal_source():
    """Masking past the valid frames needs a source none of whose samples
    depends on a later one; another source (Step-Audio's interpolated phase)
    would read the padding, so ``spectrum`` refuses ``frames`` with it."""
    hift = _hift()
    mel, phase, harmonic, _ = _vocoder_inputs(hift, 9, False, seed=0)
    hift.m_source = torch.nn.Identity()
    with pytest.raises(ValueError, match="not causal"):
        hift.spectrum(mel, phase, harmonic, None, torch.tensor([9]))


def test_vocoder_buckets_are_multiples_of_a_power_of_two():
    assert [vocoder_bucket(n, 64) for n in (1, 64, 65, 414)] == [64, 64, 128, 448]
    for step in (0, -1, 24):  # 0 was one graph per exact length; buckets are the vocoder's one graph path
        with pytest.raises(ValueError, match="power of two|outside"):
            ChatterboxModel(
                model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_vocoder_frame_bucket=step,
            )


@pytest.mark.parametrize("variant", ["chatterbox", "chatterbox_turbo"])
def test_a_vocoder_step_finer_than_a_tokens_frames_is_refused(variant):
    """Vocoder calls are whole tokens' frames (plus the fixed held-back ones),
    so they step by ``token_mel_ratio``: a finer step's extra regions could
    never replay, yet each would be warmed up and captured at startup. The
    deployment fails at construction, the regions' own rule refusing it; a
    step of one token's frames, one region per length a call can take, is
    the finest allowed."""
    ratio = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant=variant).config.s3gen.token_mel_ratio
    with pytest.raises(ValueError, match="finer than a speech token's .* startup"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant=variant, s3gen_vocoder_frame_bucket=ratio // 2)
    model = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant=variant, s3gen_vocoder_frame_bucket=ratio)
    model.config.s3gen_vocoder_frame_bucket = ratio // 2  # past the constructor too: the rule itself refuses
    with pytest.raises(ValueError, match="finer than a speech token's"):
        vocoder_buckets(model.config)
    # off, there is nothing to refuse
    ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant=variant, s3gen_vocoder_frame_bucket=ratio // 2,
        s3gen_graph_stages="solve,encoder",
    )


@pytest.mark.parametrize("variant", ["chatterbox", "chatterbox_turbo"])
def test_a_frame_bucket_finer_than_a_tokens_frames_is_refused(variant):
    """A flow solve spans whole tokens (prompt and speech), so its frames step
    by ``token_mel_ratio``: a finer frame bucket's odd regions could never
    replay, yet each would be captured at startup at every row count. Refused
    at construction by the flow regions' rule (``flow_frame_step``), as the
    vocoder's step, with either flow stage graphed; one token's frames is the
    finest allowed, a token per encoder bucket, and the eager path (graphs or
    both flow stages off) takes any bucket."""
    ratio = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant=variant).config.s3gen.token_mel_ratio
    for stages in ("solve,encoder,vocoder", "solve", "encoder"):
        with pytest.raises(ValueError, match="s3gen_frame_bucket=1 is finer than a speech token's .* startup"):
            ChatterboxModel(
                model_path_hf="ResembleAI/chatterbox", variant=variant, s3gen_frame_bucket=ratio - 1,
                s3gen_graph_stages=stages,
            )
    model = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant=variant, s3gen_frame_bucket=ratio)
    assert solve_buckets(model.config)[:2] == [ratio, 2 * ratio] and encoder_buckets(model.config)[:2] == [1, 2]
    model.config.s3gen_frame_bucket = ratio - 1  # past the constructor too: the rules themselves refuse
    for rule in (solve_buckets, encoder_buckets):
        with pytest.raises(ValueError, match="finer than a speech token's"):
            rule(model.config)
    for off in ({"s3gen_graphs": False}, {"s3gen_graph_stages": "vocoder"}):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant=variant, s3gen_frame_bucket=ratio - 1, **off)


@pytest.mark.parametrize("stream_chunk_tokens,growth,bucket,regions", [
    (50, 2.0, 64, 7 + 2), (50, 2.0, 4, 103 + 17), (50, 2.0, 2, 206 + 34), (50, 1.0, 4, 28 + 17), (0, 2.0, 4, 100),
])
def test_the_vocoder_region_count_follows_the_deployment(stream_chunk_tokens, growth, bucket, regions):
    """A region per bucket up to the cap, with the held-back excitation where
    calls carry it, and without it up to the longest call that goes without.
    At 64 frames, the default: 7 with and 2 without. At 4: the default
    ramp's 412-frame cap makes 103 with, and its first chunk's 68 frames 17
    without; a steady 50-token stream's 112 frames make 28 with; an
    unstreamed deployment's 400 frames make 100, never with. Their memory is
    the capture plan's to fit, as every other node's regions."""
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_vocoder_frame_bucket=bucket,
        stream_chunk_tokens=stream_chunk_tokens, stream_chunk_growth=growth,
    )
    buckets = model._vocoder_buckets()
    assert buckets == vocoder_buckets(model.config) and len(buckets) == regions
    streamed = stream_chunk_tokens > 0
    cap = (412 if growth > 1 else 112) if streamed else 400
    uncached_cap = 68 if streamed else 400
    assert max(frames for frames, cached in buckets if not cached) == vocoder_bucket(uncached_cap, bucket)
    assert max(frames for frames, _ in buckets) == vocoder_bucket(cap, bucket)
    assert all(cached for frames, cached in buckets if frames > vocoder_bucket(uncached_cap, bucket))
    assert any(cached for _, cached in buckets) == streamed


def test_the_vocoder_regions_go_with_the_vocoders_graph_stage():
    for knobs in ({"s3gen_graph_stages": "solve,encoder"}, {"s3gen_graphs": False}):
        model = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", **knobs)
        assert model._vocoder_buckets() == []


def test_the_s3gen_node_declares_a_vocoder_region_per_bucket():
    """A region per ``(bucket, cached)``, one request each and its bucket's
    length, largest first so the smaller captures reuse what the larger freed
    in the node's pool; no step, since the vocoder holds no engine resource.
    Its static inputs are a bucket of mel and excitation noise, the valid
    frame count, and the held-back excitation where the region has one."""
    hift = S3GenHiFTConfig()
    sub, _ = _s3_submodule(fake=_HiFTS3Gen(), vocoder_buckets=[(64, True), (64, False), (128, True)])
    configs = sub.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)
    assert list(configs) == [vocoder_region(128, True), vocoder_region(64, True), vocoder_region(64, False)]
    for label, config in configs.items():
        frames, cached = int(label.split("_F")[1].split("_")[0]), label.endswith("_cached")
        assert config.capture_batch_sizes == [1] and config.seq_len == frames and config.declare_step is None
        assert not config.required and not config.eager_fallback
        statics = config.make_static_inputs(SimpleNamespace(bs=1))
        assert {name: tuple(value.shape) for name, value in statics.items()} == {
            "mel": (1, hift.in_channels, frames), "phase": (1, hift.nb_harmonics + 1, 1),
            "harmonic": (1, hift.nb_harmonics + 1, frames * hift.upsample_factor), "frames": (1,),
            **({"cache": (1, 1, sub.cache_samples)} if cached else {}),
        }
        assert statics["frames"].tolist() == [frames]


def test_graph_stages_knob_selects_the_stages():
    """Each stage the knob names declares its regions, and only those."""
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graphs=True,
        s3gen_graph_stages="solve, vocoder",
    )
    assert model._graph_stages == ("solve", "vocoder")
    assert model._solve_buckets() and model._vocoder_buckets() and model._encoder_buckets() == []
    model = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graph_stages="encoder")
    assert model._encoder_buckets() and model._solve_buckets() == [] and model._vocoder_buckets() == []
    off = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graphs=False)
    assert off._solve_buckets() == off._encoder_buckets() == off._vocoder_buckets() == []
    with pytest.raises(ValueError, match="unknown s3gen_graph_stages"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_graph_stages="solve,hift")
    assert _make_model().config.s3gen_graph_stages == "solve,encoder,vocoder"


def _stream(sub, policy, n_tokens: int, rid="r", ahead=False, regions=None) -> list[torch.Tensor]:
    """``n_tokens`` speech tokens through a worker's ``StreamBuffer`` into the
    S3Gen node, which replays ``regions``: T3 puts one token at a time, each
    chunk is popped when ready (or, ``ahead``, none before T3 is done), and
    once T3 is done (``signal_done``) the buffer pops the rest, the last pop
    final. Returns each chunk's PCM."""
    buffer = StreamBuffer(request_id=0, edge_name=SPEECH_TOKENS, from_partition="T3", policy=policy)
    pcm = []

    def pop_ready():
        while buffer.has_chunk_ready():
            chunk = buffer.pop_chunk()
            pcm.append(_run(sub, chunk.data["data"], is_final=chunk.is_final, rid=rid, regions=regions)[1])

    for i in range(n_tokens):
        buffer.pre_read_register(str(i))
        buffer.put(str(i), torch.tensor([i % 500 + 1]))
        if not ahead:
            pop_ready()
    buffer.signal_done(n_tokens)
    pop_ready()
    assert buffer._final_chunk_emitted
    return pcm


@pytest.mark.parametrize("variant,growth,first", [
    ("chatterbox", 2.0, None), ("turbo", 2.0, None), ("chatterbox", 1.0, None), ("multilingual", 2.0, None),
    ("turbo", 2.0, 120),
])
def test_the_vocoder_caps_are_the_longest_calls_a_stream_makes(variant, growth, first):
    """Streams as a worker's buffer hands them over, popped as they come or
    all after T3 is done, behind the default context window. Ended one token
    short of the largest chunk after the first, the flush that ends them, the
    look-ahead held back before it and Turbo's trailing silence on top, is
    the longest vocoder call, and exactly the graphs' cap. Ended one token
    short of the first chunk, the flush is the longest call without a cache
    (the first chunk is the only one without), and exactly that cap. Ended on
    a chunk's boundary, the full chunk goes out unfinished and the flush after
    it carries no new token, so every call stays under the caps. A steady
    stream (growth 1) never reaches ``stream_max_chunk_tokens``; a first chunk
    larger than every later one sets the cap."""
    model = _make_model(variant)
    cfg = model.config
    cfg.stream_chunk_growth = growth
    if first:
        cfg.stream_first_chunk_tokens, cfg.stream_chunk_tokens, cfg.stream_max_chunk_tokens = first, 30, 100
    schedule, chunk = _stream_ramp(cfg)
    boundary = sum(schedule) + chunk  # where the first chunk of the largest later size ends
    first = cfg.stream_first_chunk_tokens
    cap, uncached_cap = vocoder_max_frames(cfg), vocoder_uncached_max_frames(cfg)
    cached, uncached = {}, {}  # the longest call with a cache and without one, per stream
    for ahead in (False, True):
        for n in (first - 1, first, boundary - 1, boundary):
            sub, fake = _s3_submodule(variant)
            sub.context_tokens = cfg.stream_context_tokens
            _stream(sub, model._chunk_policy(), n, ahead=ahead)
            calls = [call for call in fake.calls if call[0] == "vocode"]
            cached[n, ahead] = max((call[1] for call in calls if call[2]), default=0)
            uncached[n, ahead] = max(call[1] for call in calls if not call[2])
    assert max(*cached.values(), *uncached.values()) == cap and max(uncached.values()) == uncached_cap
    for ahead in (False, True):
        assert uncached[first - 1, ahead] == uncached_cap and uncached[first, ahead] < uncached_cap
        assert cached[boundary - 1, ahead] == max(cached.values()) > cached[boundary, ahead]
    if first > max((chunk, *schedule[1:])):
        assert cap == uncached_cap == 2 * (first - 1 + cfg.trailing_silence_tokens)
    elif growth > 1:
        # the bound the config and the docs give: 7 buckets with a cache, and 2 without (1 if the first chunk is 15)
        step = cfg.s3gen_vocoder_frame_bucket
        assert len({vocoder_bucket(n, step) for n in range(1, cap + 1)}) == 7
        assert len({vocoder_bucket(n, step) for n in range(1, uncached_cap + 1)}) == (2 if first == 35 else 1)
    else:
        assert cap == 2 * (50 - 1 + 3) + 8  # 49 new tokens, the 3 look-ahead ones, the 8 held-back frames


class _HiFTS3Gen(_FakeS3Gen):
    """``_FakeS3Gen`` with S3Gen's own vocoder path (``vocode``) over
    Chatterbox's HiFT (``hift``, else a voiced one), random weights, float64.
    Each mel frame is a function of its token, in a log-mel's range, so a
    frame solved again comes out the same."""

    dtype = torch.float64
    device = torch.device("cpu")
    vocode = S3Gen.vocode

    def __init__(self, hift: HiFTGenerator | None = None):
        super().__init__()
        self.config = S3GenConfig.standard()
        self.vocoder = _hift(voiced=True) if hift is None else hift
        self.trim_fade = torch.zeros(0, dtype=torch.float64)

    def load_weights(self, weights):
        return set()

    def tokens_to_mel(self, *args, **kwargs):
        ids = super().tokens_to_mel(*args, **kwargs)
        return torch.sin(0.37 * ids + 0.1 * torch.arange(80.0)[:, None]) - 5


def _start_s3gen(
    monkeypatch, model: ChatterboxModel, fake: _FakeS3Gen, stages=("vocoder",),
) -> tuple[S3GenSubmodule, dict]:
    """The S3Gen node as a worker loads it (``get_submodule``), ``fake`` for
    the network and its checkpoint, ``stages`` its graph stages (the vocoder's
    alone by default), and the regions the engine captures for it
    (``_s3gen_regions``)."""
    from mstar.model.chatterbox import loader
    from mstar.model.chatterbox.components import s3gen as s3gen_module

    monkeypatch.setattr(s3gen_module, "S3Gen", lambda config: fake)
    monkeypatch.setattr(loader, "iter_weights", lambda *args, **kwargs: iter(()))
    model._graph_stages = tuple(stages)
    model._s3gen_estimator_dtype = torch.float32
    voice = {"prompt_token": torch.zeros(1, 4, dtype=torch.long), "prompt_feat": torch.zeros(1, 8, 80),
             "embedding": torch.zeros(1, 192)}
    for name, value in (
        ("_weights_path", Path), ("_builtin_voice", lambda: {"gen": voice}),
        ("_s3_tokenizer", lambda device: None), ("_watermarker", lambda device: None),
    ):
        monkeypatch.setattr(model, name, value, raising=False)
    sub = model.get_submodule(S3GEN_NODE, "cpu")
    _bind_stream(sub)
    return sub, _s3gen_regions(sub)


@pytest.mark.parametrize("short", [1, 0], ids=["before-a-boundary", "on-a-boundary"])
def test_a_streamed_ramp_replays_the_vocoder_regions_and_matches_the_eager_stream(monkeypatch, short):
    """A stream over the whole ramp through a worker's buffer, with the real
    vocoder, ended one token short of the largest chunk (its longest call,
    at the cap) or on its boundary: every chunk replays one of the node's 9
    regions (7 buckets with the held-back excitation, 2 without, which the
    first chunk reaches; none runs eagerly), and the stitched audio is the
    eager vocoder's stream."""
    model = _make_model()
    model.config.stream_context_tokens = 0  # as `_s3_submodule`'s eager node
    schedule, chunk = _stream_ramp(model.config)
    n_tokens = sum(schedule) + chunk - short
    eager, _ = _s3_submodule(fake=_HiFTS3Gen())
    sub, regions = _start_s3gen(monkeypatch, model, _HiFTS3Gen())
    assert len(regions) == 9
    calls = _spy_spectrum(sub.s3gen.vocoder)
    audio = {False: torch.cat(_stream(eager, model._chunk_policy(), n_tokens)).int()}
    audio[True] = torch.cat(_stream(sub, model._chunk_policy(), n_tokens, regions=regions)).int()
    assert len(calls) >= len(schedule) + 1 and all(padded for _, padded, _ in calls), "a chunk ran eagerly"
    assert sum(runner.calls for runner in regions.values()) == len(calls)
    assert audio[True].shape == audio[False].shape and audio[False].abs().max() > 100, "not silence"
    assert (audio[True] - audio[False]).abs().max() <= 1


def test_an_unstreamed_model_replays_utterances_up_to_the_largest_bucket_and_runs_longer_ones_eagerly(monkeypatch):
    """``stream_chunk_tokens=0`` hands each utterance to S3Gen whole, one
    vocoder call that never carries the held-back excitation: the node's 7
    regions are the buckets without it, up to the one that holds the cap. An
    utterance at the cap, or past it but inside that bucket, replays it; one
    past the bucket runs the vocoder eagerly at its own length."""
    model = _make_model()
    model.config.stream_chunk_tokens = 0
    cap = vocoder_max_frames(model.config)
    sub, regions = _start_s3gen(monkeypatch, model, _HiFTS3Gen())
    assert len(regions) == 7 and not any(label.endswith("_cached") for label in regions)
    calls = _spy_spectrum(sub.s3gen.vocoder)
    longest = model.config.stream_max_chunk_tokens  # tokens, two mel frames each: the cap's 400 frames
    largest = vocoder_bucket(cap, 64)
    assert cap == 2 * longest and largest == 448
    for i, n in enumerate((longest, longest + 1, largest // 2, largest // 2 + 1)):
        calls.clear()
        _stream(sub, model._chunk_policy(), n, rid=f"r{i}", regions=regions)
        # inside the largest bucket a replay of it, past it the eager vocoder at its own length
        assert calls == ([(largest, True, False)] if 2 * n <= largest else [(2 * n, False, False)])
    assert sum(runner.calls for runner in regions.values()) == 3


class _StandInEncoder(torch.nn.Module):
    """The flow's token encoder in shape only: two frames per token carrying
    its id in every channel, zero past each row's length, and the frames'
    mask. Each call is recorded as ``("encode", rows, tokens)``."""

    def __init__(self, calls: list):
        super().__init__()
        self.calls = calls

    def forward(self, tokens, lens):
        self.calls.append(("encode", tokens.shape[0], tokens.shape[1]))
        valid = torch.arange(2 * tokens.shape[1])[None, :] < 2 * lens[:, None]
        mu = tokens.double().repeat_interleave(2, dim=1)[:, None, :].expand(-1, 80, -1) * valid[:, None, :]
        return mu.contiguous(), valid[:, None, :]

    def project_speaker(self, embedding):
        return embedding[:, :80]


class _FlowS3Gen(_FakeS3Gen):
    """``_FakeS3Gen`` with S3Gen's own batched flow path
    (``tokens_to_mel_rows``) over stand-ins, float64: the encoder above and a
    solve that mixes its inputs frame by frame under the mask, so padded
    frames and rows cannot reach the valid ones. ``flow_calls`` records each
    encoder and solve call, ``("solve", rows, frames, steps)``, eager or a
    region's."""

    dtype = torch.float64
    device = torch.device("cpu")
    tokens_to_mel_rows = S3Gen.tokens_to_mel_rows

    def __init__(self):
        super().__init__()
        self.config = S3GenConfig.standard()
        self.flow_calls = []
        self.flow_encoder = _StandInEncoder(self.flow_calls)

    def solve(self, mu, mask, spks, cond, noise, n_timesteps):
        self.flow_calls.append(("solve", mu.shape[0], mu.shape[-1], n_timesteps))
        return (mu + torch.sin(mu) + 0.5 * cond + noise + spks[:, :, None]) * mask * n_timesteps

    def load_weights(self, weights):
        return set()


def _voice(prompt_tokens: int = 4) -> ReferenceConditioning:
    return ReferenceConditioning(
        prompt_tokens=torch.arange(1, prompt_tokens + 1)[None], prompt_feat=torch.zeros(1, 2 * prompt_tokens, 80),
        embedding=torch.linspace(-1, 1, 192)[None],
    )


def test_the_flow_regions_replay_the_smallest_bucket_that_holds_a_batch():
    """The encoder and the solve replay the smallest captured bucket that
    holds a batch's tokens or frames at its row count, the batch padded behind
    zero lengths and masks (rows to a captured count, tokens and frames to the
    bucket), and the valid part is the eager call's; the encoder's frames come
    back as its bucket's. More rows than any capture, a step count other than
    the regions', or nothing captured large enough: eager, at the batch's own
    shape. A bucket the plan left out with a larger one captured replays that."""
    fake = _FlowS3Gen()
    sub, _ = _s3_submodule(fake=fake, solve_buckets=[64, 128], encoder_buckets=[32, 64], graph_rows=[1, 2, 4])
    regions = _s3gen_regions(sub)
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(1, 500, (3, 40), generator=g)
    lens = torch.tensor([40, 31, 7])
    with torch.no_grad():
        eager_mu, eager_masks = fake.flow_encoder(tokens, lens)
        fake.flow_calls.clear()
        mu, masks = sub._encode(regions, tokens, lens)
    assert fake.flow_calls == [("encode", 4, 64)]  # 3 rows padded to 4, 40 tokens to the 64 bucket
    assert mu.shape == (3, 80, 128) and masks.shape == (3, 1, 128)
    assert torch.equal(mu[..., :80], eager_mu) and not mu[..., 80:].any()
    assert torch.equal(masks[..., :80], eager_masks) and not masks[..., 80:].any()
    valid = torch.arange(100)[None, None] < torch.tensor([100, 70, 20])[:, None, None]
    mask = valid.double()
    inputs = [
        torch.randn(3, 80, 100, generator=g, dtype=torch.float64) * mask, mask,
        torch.randn(3, 80, generator=g, dtype=torch.float64),
        torch.randn(3, 80, 100, generator=g, dtype=torch.float64),
        torch.randn(3, 80, 100, generator=g, dtype=torch.float64),
    ]
    steps = sub.solve_steps
    with torch.no_grad():
        eager = fake.solve(*inputs, steps)
        fake.flow_calls.clear()
        assert torch.equal(sub._flow_solve(regions, *inputs, steps), eager)
        assert fake.flow_calls == [("solve", 4, 128, steps)]
        fake.flow_calls.clear()
        five = [torch.cat([t, t[:2]]) for t in inputs]
        assert torch.equal(sub._flow_solve(regions, *five, steps), fake.solve(*five, steps))
        assert torch.equal(sub._flow_solve(regions, *inputs, steps + 1), fake.solve(*inputs, steps + 1))
        assert sub._encode(regions, tokens[:, :1].repeat(1, 70), lens.clamp(max=70))[0].shape[-1] == 140
    assert fake.flow_calls[::2] == [("solve", 5, 100, steps), ("solve", 3, 100, steps + 1), ("encode", 3, 70)]
    assert [regions[label].calls for label in (solve_region(128), encoder_region(64))] == [1, 1]
    # the 64 buckets left out: a 40-frame solve replays 128; 128 left out too, it runs eagerly
    small = [t[..., :40] if t.dim() == 3 else t for t in inputs]
    for drop, replayed in (({solve_region(64)}, ("solve", 4, 128, steps)), (
            {solve_region(64), solve_region(128)}, ("solve", 3, 40, steps))):
        fake.flow_calls.clear()
        with torch.no_grad():
            out = sub._flow_solve(_s3gen_regions(sub, drop=drop), *small, steps)
        assert fake.flow_calls[-1] == replayed and torch.equal(out, fake.solve(*small, steps))


def test_the_s3gen_node_declares_flow_regions_at_every_row_count():
    """A region per solve frame bucket and per encoder token bucket, each
    captured at every row count a batch pads to, each stage's largest first
    (then the vocoder's, one request each); no step, no eager fallback (a
    call no region holds runs eagerly at its own shape). Their static inputs
    are a full batch of the bucket, every frame or token valid until a call
    writes its own mask or lengths."""
    sub, _ = _s3_submodule(
        fake=_FlowS3Gen(), solve_buckets=[64, 128], encoder_buckets=[32, 64], graph_rows=[1, 2, 4, 8],
        vocoder_buckets=[(64, True)],
    )
    configs = sub.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.float32)
    assert list(configs) == [
        solve_region(128), solve_region(64), encoder_region(64), encoder_region(32), vocoder_region(64, True),
    ]
    for label, length in ((solve_region(128), 128), (encoder_region(32), 32)):
        config = configs[label]
        assert config.capture_batch_sizes == [1, 2, 4, 8] and config.seq_len == length
        assert config.declare_step is None and not config.required and not config.eager_fallback
    solve = configs[solve_region(128)].make_static_inputs(SimpleNamespace(bs=4))
    assert {name: (tuple(t.shape), t.dtype) for name, t in solve.items()} == {
        "mu": ((4, 80, 128), torch.float64), "mask": ((4, 1, 128), torch.float64), "spks": ((4, 80), torch.float64),
        "cond": ((4, 80, 128), torch.float64), "noise": ((4, 80, 128), torch.float64),
    }
    assert solve["mask"].all()
    encoder = configs[encoder_region(32)].make_static_inputs(SimpleNamespace(bs=2))
    assert encoder["tokens"].shape == (2, 32) and encoder["tokens"].dtype == torch.long
    assert encoder["lens"].tolist() == [32, 32]


@pytest.mark.parametrize("variant,knobs,window", [
    ("chatterbox", {}, 25 + 200 + 3), ("chatterbox_turbo", {}, 25 + 200 + 3 + 2), ("multilingual", {}, 228),
    ("chatterbox", {"stream_chunk_tokens": 0}, 200), ("chatterbox", {"stream_context_tokens": 0}, 200 + 3),
    ("chatterbox", {"stream_chunk_growth": 1.0}, 25 + 50 + 3),
])
def test_the_flow_regions_follow_the_deployment(variant, knobs, window):
    """The solve's frame buckets (every 64) and the encoder's token buckets
    (every 32, a frame bucket's tokens) reach the longest solve: a 10 s
    reference's 250 prompt tokens and the longest window a chunk solves, its
    context, the largest chunk and the look-ahead (Turbo's flush adds its
    trailing silence, one token short). Unstreamed, an utterance of
    ``stream_max_chunk_tokens``; with the whole history as context, a window
    without it, past which a solve runs eagerly. 15 regions each on English."""
    cfg = ChatterboxConfig.from_variant(variant)
    for name, value in knobs.items():
        setattr(cfg, name, value)
    longest = max_reference_tokens(cfg) + window
    assert max_reference_tokens(cfg) == 250 and flow_max_tokens(cfg) == longest
    assert encoder_buckets(cfg) == list(range(32, -(-longest // 32) * 32 + 1, 32))
    assert solve_buckets(cfg) == list(range(64, -(-2 * longest // 64) * 64 + 1, 64))
    if not knobs:
        assert len(encoder_buckets(cfg)) == len(solve_buckets(cfg)) == 15


def test_a_batched_step_replays_the_flow_regions_and_matches_the_eager_node(monkeypatch):
    """Three requests' chunks in one step of the S3Gen node a worker loads
    with the solve's and the encoder's stages, one streamed and two final, of
    different lengths: the encoder and the solve each replay the smallest
    region that holds the batch padded to four rows, and every request's
    audio is the eager node's. Requests asking for their own step count
    solve eagerly, behind the encoder's replay."""
    nodes = {}
    for stages in (("solve", "encoder"), ()):
        fake = _FlowS3Gen()
        nodes[stages] = (*_start_s3gen(monkeypatch, _make_model(), fake, stages=stages), fake)
    sub, regions, fake = nodes["solve", "encoder"]
    # 15 buckets each on English, at every row count up to `s3gen_max_batch_size`
    assert len(regions) == 30 and all(runner.can_run(8) and not runner.can_run(9) for runner in regions.values())
    chunks = {0: (torch.arange(1, 41) * 7 % 500 + 1, True), 1: (torch.arange(60, 83), False),
              2: (torch.arange(300, 309), True)}
    for steps in (None, 4):
        audio = {}
        for stages, (node, runners, flow) in nodes.items():
            prepared = {}
            for rid, (tokens, final) in chunks.items():
                node.stream.host_fields.open(rid)  # a fresh stream each round
                info = _s3_info(rid=rid)
                info.step_metadata = {} if steps is None else {"n_cfm_timesteps": steps}
                prepared[rid] = node.prepare_inputs(
                    "s3gen_chunk", info, {SPEECH_TOKENS: [tokens]}, is_final_stream_chunk=final,
                )
            flow.flow_calls.clear()
            audio[stages] = _s3gen_step(node, prepared, runners)
        # 4 built-in prompt tokens and 40 of the longest row: the 64-token bucket, its 128 frames
        assert fake.flow_calls == [("encode", 4, 64), ("solve", 4 if steps is None else 3, 128, steps or 10)]
        for rid in chunks:
            assert torch.equal(audio["solve", "encoder"][rid], audio[()][rid])
            assert audio[()][rid].abs().max() > 100, "not silence"


# ---------------------------------------------------------------------------
# Multilingual variant: config, registry and the pure-Python text preprocessing
# ---------------------------------------------------------------------------


def test_multilingual_variant_config_and_registry():
    cfg = ChatterboxConfig.from_variant("chatterbox_multilingual")
    assert cfg.is_multilingual and not cfg.is_turbo
    assert cfg.t3.text_vocab_size == 2454 and cfg.t3.cond_len == 34  # the English T3 with a wider text table
    assert cfg.t3_weights == "t3_mtl23ls_v2.safetensors"
    assert cfg.text_tokenizer_file == "grapheme_mtl_merged_expanded_v1.json"
    assert cfg.cangjie_file == "Cangjie5_TC.json" and cfg.default_language == "en"
    assert cfg.s3gen_weights == ChatterboxConfig.chatterbox().s3gen_weights
    assert HF_MODELS["chatterbox_multilingual"] == {"model_path_hf": "ResembleAI/chatterbox", "variant": "multilingual"}
    assert get_model_class("chatterbox_multilingual") is ChatterboxModel
    yaml_cfg = yaml.safe_load((CONFIGS / "chatterbox_multilingual.yaml").read_text())
    assert yaml_cfg["model"] == "chatterbox_multilingual"


def test_registry_kwargs_build_the_multilingual_model():
    """The servers construct models from ``model_init_kwargs``; the variant has to arrive."""
    assert ChatterboxModel(**model_init_kwargs("chatterbox_multilingual")).config.is_multilingual


def test_language_id_reaches_the_multilingual_tokenizer_only():
    model = _make_model()
    model.config = ChatterboxConfig.multilingual()
    seen = []

    class _MtlStub:
        def __call__(self, text, language_id=None):
            seen.append(language_id)
            return torch.tensor([255, 5, 0])

    model.tokenizer = _MtlStub()
    ChatterboxModel._tokenize(model, "Hallo", "de")
    ChatterboxModel._tokenize(model, "Hello", None)  # falls back to the deployment default
    assert seen == ["de", "en"]
    english = _make_model()
    assert ChatterboxModel._tokenize(english, "Hello", "de").tolist() == english.tokenizer("Hello").tolist()
    # undeclared there, so the server reports it as ignored
    assert "language_id" not in english.request_kwargs()


def test_multilingual_text_preprocessing_steps(tmp_path):
    from mstar.model.chatterbox.components.text import CangjieConverter, decompose_hangul

    # Hangul syllables become jamo; other characters pass through
    assert decompose_hangul("한글 abc") == "\u1112\u1161\u11ab\u1100\u1173\u11af abc"
    # Cangjie: code letters as tokens, a terminator per character, an index for a shared code
    table = tmp_path / "cj.json"
    table.write_text(json.dumps(["你\tonf", "好\tvnd", "妳\tvnf", "奶\tvnd"]), encoding="utf-8")
    cj = CangjieConverter(table)
    cj.segmenter = None  # spacy_pkuseg, when installed, splits words first; check the spelling alone
    assert cj.encode_glyph("你") == "onf" and cj.encode_glyph("奶") == "vnd1" and cj.encode_glyph("a") is None
    assert cj("你好!") == "[cj_o][cj_n][cj_f][cj_.][cj_v][cj_n][cj_d][cj_.]!"
    # the multilingual punctuation table accepts CJK sentence enders
    from mstar.model.chatterbox.components.text import punc_norm

    assert punc_norm("今天天气很好。", multilingual=True) == "今天天气很好。"
    assert punc_norm("今天天气很好。") == "今天天气很好。."


def test_s3gen_batch_size_knob_and_graph_rows():
    """``s3gen_max_batch_size`` sizes the padded solve and the captured row counts."""
    from mstar.model.chatterbox.chatterbox_model import _graph_rows

    assert _graph_rows(8) == (1, 2, 4, 8)
    assert _graph_rows(16) == (1, 2, 4, 8, 16)
    assert _graph_rows(12) == (1, 2, 4, 8, 12)
    assert _graph_rows(1) == (1,)
    model = ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_max_batch_size=16)
    assert model.config.s3gen_max_batch_size == 16
    with pytest.raises(ValueError, match="at least 1"):
        ChatterboxModel(model_path_hf="ResembleAI/chatterbox", variant="chatterbox", s3gen_max_batch_size=0)
    config = ChatterboxConfig.chatterbox()
    config.s3gen_max_batch_size = 16
    sub = S3GenSubmodule(
        _FakeS3Gen(), s3_tokenizer=None, config=config, builtin_voice=SimpleNamespace(num_prompt_tokens=4),
    )
    _bind_stream(sub)
    assert sub.max_batch_size("s3gen_chunk") == 16
    one = [_prepare(sub, {SPEECH_TOKENS: [torch.tensor([1, 2])]}, rid="a")]
    assert sub.can_batch(None, one * 16) and not sub.can_batch(None, one * 17) and not sub.can_batch(None, one)


def test_s3gen_node_advertises_its_batch_size_to_the_scheduler():
    """The micro-scheduler only groups requests up to ``max_batch_size``; the
    base default is one, which would silently disable the batched flow solve."""
    sub, _ = _s3_submodule()
    assert sub.max_batch_size("s3gen_chunk") == sub.MAX_BATCH_SIZE == 8
    assert sub.max_batch_size("s3gen_chunk_voice") == 8


def _new_tokens_per_chunk(policy, tokens: int) -> list[int]:
    """The new tokens each chunk of a ``tokens``-long stream carries, T3 putting one token at a time."""
    buffer = StreamBuffer(request_id=0, edge_name=SPEECH_TOKENS, from_partition="T3", policy=policy)
    sizes = []
    for i in range(tokens):
        buffer.pre_read_register(str(i))
        buffer.put(str(i), torch.tensor([i]))
        while buffer.has_chunk_ready():
            chunk = buffer.pop_chunk()
            sizes.append(chunk.num_items - chunk.context_items)
    return sizes


def test_chunk_policy_growth_knobs_reach_the_ramp():
    model = ChatterboxModel(
        model_path_hf="ResembleAI/chatterbox", variant="chatterbox", stream_first_chunk_tokens=15,
        stream_chunk_tokens=25, stream_chunk_growth=2.0, stream_max_chunk_tokens=100,
    )
    assert _new_tokens_per_chunk(model._chunk_policy(), 290) == [15, 25, 50, 100, 100]
    # the shipped default: 35, then 50, 100, 200, 200 ... with a 25-token context window
    default = _make_model()
    assert default.config.stream_context_tokens == 25
    assert _new_tokens_per_chunk(default._chunk_policy(), 585) == [35, 50, 100, 200, 200]


def test_a_chunk_growth_below_one_is_refused():
    model = _make_model()
    model.config.stream_chunk_growth = 0.5
    with pytest.raises(ValueError, match=r"growth must be >= 1, got 0\.5"):
        model._chunk_policy()


def test_s3gen_keeps_the_reference_for_chunks_without_the_clip():
    """The clip rides with the first chunk only; later chunks arrive with
    signal-only voice edges and must reuse the conditioned reference, which
    the stream's Value holds, rather than fall back to the built-in voice."""
    sub, fake = _s3_submodule()
    clip = ReferenceConditioning(
        prompt_tokens=torch.tensor([[7, 8, 9]]), prompt_feat=torch.randn(1, 6, 80), embedding=torch.randn(1, 192),
    )
    sub.condition = lambda wav: clip  # noqa: E731
    voice = {REF_AUDIO: [torch.randn(2400)], VOICE_KEY: [torch.tensor([12345])]}

    a, _ = _run(sub, torch.tensor([1, 2, 3]), is_final=False, edges=voice)
    b, _ = _run(sub, torch.arange(1, 7), is_final=True, edges={REF_AUDIO: [], VOICE_KEY: []})
    assert a.kwargs["ref"] is clip and b.kwargs["ref"] is None
    used = fake.calls[-2][4]
    assert all(torch.equal(getattr(used, name), getattr(clip, name))
               for name in ("prompt_tokens", "prompt_feat", "embedding"))
    # another request without any clip still gets the built-in voice
    c = _prepare(sub, {SPEECH_TOKENS: [torch.tensor([7])]}, rid="other")
    assert c.kwargs["ref"] is sub.builtin_voice



# ── generation-input contract ───────────────────────────────────────────────

@pytest.mark.parametrize("variant", ["chatterbox", "multilingual", "turbo"])
def test_request_kwargs_cover_every_knob_read(variant):
    model = _make_model(variant)
    keys = model.request_kwargs()
    knobs = set(model.resolve_generation_kwargs({})) - {"max_new_tokens"}
    assert knobs | {"max_output_tokens", "seed", "voice"} <= keys
    # folded into max_output_tokens at the API; never read here
    assert not keys & {"max_new_tokens", "max_tokens", "do_sample", "speed", "ref_audio"}
    assert ("language_id" in keys) == (variant == "multilingual")


def test_max_output_tokens_limit_is_the_deployment_cap():
    model = _make_model()
    model.config.max_new_tokens_limit = 500
    assert model.get_max_output_tokens(max_output_tokens=500) == 500
    with pytest.raises(ValueError, match="limit of 500"):
        model.get_max_output_tokens(max_output_tokens=501)
    # the alias is folded at the API; the model reads max_output_tokens only
    assert model.get_max_output_tokens(max_new_tokens=7) == 500


def test_do_sample_is_not_a_greedy_switch():
    model = _make_model()
    assert model.resolve_generation_kwargs({"do_sample": False})["temperature"] == 0.8
    assert model.resolve_generation_kwargs({"temperature": 0})["temperature"] == 0.0


def test_null_is_the_default():
    model = _make_model()
    assert model.resolve_generation_kwargs({"temperature": None, "seed": None}) == (
        model.resolve_generation_kwargs({})
    )


@pytest.mark.parametrize("voice", ["", "   ", 3, True])
def test_bad_voice_is_a_client_error(voice):
    with pytest.raises(ValueError, match="voice must be a non-empty name"):
        _make_model().process_prompt("hello", ["text"], ["audio"], voice=voice)


def test_penalize_prompt_reaches_the_sampler():
    model = _make_model()
    cfg = model.get_request_resource_configs([], [], {})[T3_SAMPLER]
    assert isinstance(cfg, SampleSettings) and cfg.penalize_prompt is True
    cfg = model.get_request_resource_configs([], [], {"penalize_prompt": False})[T3_SAMPLER]
    assert cfg.penalize_prompt is False


def test_turbo_defaults_pass_and_absent_keys_take_them():
    turbo = _make_model("turbo")
    knobs = turbo.resolve_generation_kwargs({})
    assert (knobs["cfg_weight"], knobs["exaggeration"], knobs["min_p"]) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="Chatterbox-Turbo has no min_p; send 0.0"):
        turbo.resolve_generation_kwargs({"min_p": 0.05})


def test_language_id_only_reaches_the_multilingual_tokenizer():
    seen = []
    model = _make_model()
    model.tokenizer = lambda text, **kwargs: seen.append(kwargs) or torch.arange(1, 6)
    model.process_prompt("hello", ["text"], ["audio"], language_id="fr")
    assert seen == [{}]
