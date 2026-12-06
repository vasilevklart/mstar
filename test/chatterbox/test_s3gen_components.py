"""CPU parity of the M* S3Gen components against the reference package.

Loads the real ``s3gen.safetensors`` / ``s3gen_meanflow.safetensors`` from the
HF cache and compares, on the built-in voice, the flow encoder output, the
flow-matched mel, the vocoded waveform and the reference embedding with
``chatterbox.models.s3gen.S3Gen``. Skipped without the package or the weights.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import pytest
import torch

# a submodule of the reference: mstar/model/chatterbox also answers to `chatterbox` once pytest
# puts mstar/model on sys.path for the model-local tests
pytest.importorskip("chatterbox.models")
from safetensors.torch import load_file  # noqa: E402

from mstar.model.chatterbox.components.s3gen import ReferenceConditioning, S3Gen  # noqa: E402
from mstar.model.chatterbox.config import S3GenConfig  # noqa: E402
from mstar.model.chatterbox.loader import iter_weights, resolve_snapshot  # noqa: E402

NUM_TOKENS = 40


def _snapshot(repo: str) -> Path | None:
    try:
        return Path(resolve_snapshot(repo))
    except Exception:
        return None


VARIANTS = {
    "standard": ("ResembleAI/chatterbox", "s3gen.safetensors", False, 10),
    "meanflow": ("ResembleAI/chatterbox-turbo", "s3gen_meanflow.safetensors", True, 2),
}


def _load_pair(variant: str):
    repo, filename, meanflow, n_steps = VARIANTS[variant]
    snap = _snapshot(repo)
    if snap is None or not (snap / filename).is_file():
        pytest.skip(f"{repo}/{filename} is not in the HF cache")
    from chatterbox.models.s3gen import S3Gen as RefS3Gen

    ref = RefS3Gen(meanflow=meanflow)
    ref.load_state_dict(load_file(str(snap / filename)), strict=False)
    ref.eval()

    config = S3GenConfig.meanflow_distilled() if meanflow else S3GenConfig.standard()
    mine = S3Gen(config)
    mine.load_weights(iter_weights(snap / filename))
    mine.eval()

    conds = torch.load(snap / "conds.pt", map_location="cpu", weights_only=True)["gen"]
    ref_dict = {
        "prompt_token": conds["prompt_token"],
        "prompt_token_len": conds["prompt_token_len"],
        "prompt_feat": conds["prompt_feat"],
        "prompt_feat_len": conds["prompt_feat_len"],
        "embedding": conds["embedding"],
    }
    mine_ref = ReferenceConditioning(
        prompt_tokens=conds["prompt_token"], prompt_feat=conds["prompt_feat"], embedding=conds["embedding"],
    )
    return ref, mine, ref_dict, mine_ref, n_steps


@pytest.fixture(scope="module", params=list(VARIANTS))
def pair(request):
    return request.param, _load_pair(request.param)


def _tokens(mine_ref: ReferenceConditioning) -> torch.Tensor:
    # a slice of the built-in voice's own prompt tokens: valid codes, realistic statistics
    return mine_ref.prompt_tokens[:, 20:20 + NUM_TOKENS].clone()


def _snr_db(ref: torch.Tensor, other: torch.Tensor) -> float:
    err = (ref - other).pow(2).sum()
    return float(10 * torch.log10(ref.pow(2).sum() / err.clamp_min(1e-20)))


def test_flow_encoder_mu_matches(pair):
    variant, (ref, mine, ref_dict, mine_ref, _) = pair
    tokens = _tokens(mine_ref)
    full = torch.cat([ref_dict["prompt_token"], tokens], dim=1)
    lens = torch.tensor([full.shape[1]])
    with torch.no_grad():
        mask = torch.ones(1, full.shape[1], 1)
        h = ref.flow.input_embedding(full) * mask
        h, h_masks = ref.flow.encoder(h, lens)
        ref_mu = ref.flow.encoder_proj(h).transpose(1, 2)
        my_mu, my_masks = mine.flow_encoder(full, lens)
    assert my_mu.shape == ref_mu.shape == (1, 80, 2 * full.shape[1])
    assert torch.equal(my_masks, h_masks)
    diff = (my_mu - ref_mu).abs().max().item()
    print(f"[{variant}] flow encoder mu max abs diff {diff:.3e}")
    assert diff < 1e-4


def test_tokens_to_mel_matches(pair):
    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    tokens = _tokens(mine_ref)
    torch.manual_seed(1234)
    with torch.no_grad():
        ref_mel = ref.flow_inference(tokens, ref_dict=dict(ref_dict), n_cfm_timesteps=n_steps, finalize=True)
    torch.manual_seed(1234)
    my_mel = mine.tokens_to_mel(tokens, torch.tensor([NUM_TOKENS]), mine_ref, n_timesteps=n_steps)
    assert my_mel.shape == ref_mel.shape == (1, 80, 2 * NUM_TOKENS)
    diff = (my_mel - ref_mel).abs().max().item()
    print(f"[{variant}] mel max abs diff {diff:.3e} (ref mel range {ref_mel.min():.2f}..{ref_mel.max():.2f})")
    assert diff < 1e-3


def test_mel_to_wav_matches(pair):
    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    tokens = _tokens(mine_ref)
    torch.manual_seed(7)
    with torch.no_grad():
        mel = ref.flow_inference(tokens, ref_dict=dict(ref_dict), n_cfm_timesteps=n_steps, finalize=True)
    torch.manual_seed(99)
    with torch.no_grad():
        ref_wav, _ = ref.hift_inference(mel, None)
    torch.manual_seed(99)
    my_wav = mine.mel_to_wav(mel, fade_in=False)
    assert my_wav.shape == ref_wav.shape == (1, 2 * NUM_TOKENS * 480)
    diff = (my_wav - ref_wav).abs().max().item()
    snr = _snr_db(ref_wav, my_wav)
    print(f"[{variant}] wav max abs diff {diff:.3e}, SNR {snr:.1f} dB")
    assert diff < 1e-3
    assert snr > 60
    assert torch.allclose(mine.trim_fade, ref.trim_fade)


def test_end_to_end_inference_matches(pair):
    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    tokens = _tokens(mine_ref)
    torch.manual_seed(2024)
    with torch.no_grad():
        ref_wav, _ = ref.inference(speech_tokens=tokens, ref_dict=dict(ref_dict), n_cfm_timesteps=n_steps)
    torch.manual_seed(2024)
    mel = mine.tokens_to_mel(tokens, torch.tensor([NUM_TOKENS]), mine_ref, n_timesteps=n_steps)
    my_wav = mine.mel_to_wav(mel)
    diff = (my_wav - ref_wav).abs().max().item()
    print(f"[{variant}] end-to-end wav max abs diff {diff:.3e}, SNR {_snr_db(ref_wav, my_wav):.1f} dB")
    assert diff < 1e-3


def test_batched_tokens_to_mel_matches_single(pair):
    """Two requests of different lengths in one padded batch reproduce the
    single-request mels (same noise per request)."""
    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    tokens = _tokens(mine_ref)
    a, b = tokens, tokens[:, :NUM_TOKENS - 7]
    prompt = mine_ref.num_prompt_tokens
    gen = torch.Generator().manual_seed(5)
    noise_a = torch.randn(1, 80, 2 * (prompt + a.shape[1]), generator=gen)
    noise_b = torch.randn(1, 80, 2 * (prompt + b.shape[1]), generator=gen)
    mel_a = mine.tokens_to_mel(a, torch.tensor([a.shape[1]]), mine_ref, n_timesteps=n_steps, noise=noise_a)
    mel_b = mine.tokens_to_mel(b, torch.tensor([b.shape[1]]), mine_ref, n_timesteps=n_steps, noise=noise_b)

    padded = torch.zeros(2, a.shape[1], dtype=torch.long)
    padded[0] = a[0]
    padded[1, : b.shape[1]] = b[0]
    noise = torch.zeros(2, 80, 2 * (prompt + a.shape[1]))
    noise[0] = noise_a[0]
    noise[1, :, : noise_b.shape[-1]] = noise_b[0]
    mel = mine.tokens_to_mel(padded, torch.tensor([a.shape[1], b.shape[1]]), mine_ref, n_timesteps=n_steps, noise=noise)
    diff_a = (mel[0] - mel_a[0]).abs().max().item()
    diff_b = (mel[1, :, : 2 * b.shape[1]] - mel_b[0]).abs().max().item()
    print(f"[{variant}] batched vs single: {diff_a:.3e} / {diff_b:.3e}")
    assert diff_a < 1e-3 and diff_b < 1e-3


def test_tokens_to_mel_rows_matches_single_per_row(pair):
    """Rows with their own reference (different prompt lengths), look-ahead
    state and noise, solved as one batch, reproduce each row's single-request
    mel: a final row, a streaming row with the look-ahead cut, and a row with
    a shorter prompt."""
    from mstar.model.chatterbox.components.s3gen import FlowRow, ReferenceConditioning

    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    tokens = _tokens(mine_ref)[0]
    short_ref = ReferenceConditioning(
        prompt_tokens=mine_ref.prompt_tokens[:, :-11],
        prompt_feat=mine_ref.prompt_feat[:, :-22],
        embedding=mine_ref.embedding,
    )
    gen = torch.Generator().manual_seed(9)
    rows = [
        (tokens, mine_ref, True),
        (tokens[: NUM_TOKENS - 5], mine_ref, False),
        (tokens[: NUM_TOKENS - 9], short_ref, True),
    ]
    flow_rows, singles = [], []
    for toks, r, final in rows:
        noise = torch.randn(1, 80, 2 * (r.num_prompt_tokens + toks.numel()), generator=gen)
        flow_rows.append(FlowRow(tokens=toks, ref=r, finalize=final, noise=noise))
        singles.append(mine.tokens_to_mel(
            toks[None], torch.tensor([toks.numel()]), r, n_timesteps=n_steps, noise=noise, finalize=final,
        ))

    mels = mine.tokens_to_mel_rows(flow_rows, n_timesteps=n_steps)

    for (toks, r, final), mel, single in zip(rows, mels, singles, strict=True):
        usable = toks.numel() - (0 if final else 3)
        assert mel.shape == (1, 80, 2 * usable) == single.shape
        diff = (mel - single).abs().max().item()
        print(f"[{variant}] rows vs single (final={final}, prompt={r.num_prompt_tokens}): {diff:.3e}")
        assert diff < 1e-3


def test_frame_bucketed_rows_match_exact_length(pair):
    """Padding the solve to a frame bucket (for a compiled or graph-captured
    estimator) must not change the valid frames."""
    from mstar.model.chatterbox.components.s3gen import FlowRow

    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    tokens = _tokens(mine_ref)[0]
    gen = torch.Generator().manual_seed(21)
    rows = []
    for toks, final in ((tokens, True), (tokens[: NUM_TOKENS - 6], False)):
        noise = torch.randn(1, 80, 2 * (mine_ref.num_prompt_tokens + toks.numel()), generator=gen)
        rows.append(FlowRow(tokens=toks, ref=mine_ref, finalize=final, noise=noise))
    exact = mine.tokens_to_mel_rows(rows, n_timesteps=n_steps)
    bucketed = mine.tokens_to_mel_rows(rows, n_timesteps=n_steps, frame_bucket=64)
    for a, b in zip(exact, bucketed, strict=True):
        assert a.shape == b.shape
        diff = (a - b).abs().max().item()
        print(f"[{variant}] bucketed vs exact: {diff:.3e}")
        assert diff < 1e-3


def test_low_precision_estimator_stays_close_to_float32(pair):
    """A bfloat16 estimator under the float32 Euler state must give the same
    mel up to rounding: the mixed-precision loop casts per step and back."""
    import copy

    from mstar.model.chatterbox.components.s3gen import FlowRow

    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    tokens = _tokens(mine_ref)[0]
    noise = torch.randn(
        1, 80, 2 * (mine_ref.num_prompt_tokens + tokens.numel()), generator=torch.Generator().manual_seed(5),
    )
    rows = [FlowRow(tokens=tokens, ref=mine_ref, finalize=True, noise=noise)]
    exact = mine.tokens_to_mel_rows(rows, n_timesteps=n_steps)[0]
    low = copy.deepcopy(mine)
    low.decoder.set_estimator_dtype(torch.bfloat16)
    assert low.decoder.estimator.final_proj.weight.dtype == torch.bfloat16
    got = low.tokens_to_mel_rows(rows, n_timesteps=n_steps)[0]
    assert got.dtype == torch.float32 and got.shape == exact.shape
    a, b = exact.flatten() - exact.mean(), got.flatten() - got.mean()
    corr = float((a * b).sum() / (a.norm() * b.norm()))
    diff = (got - exact).abs().max().item()
    print(f"[{variant}] bf16 estimator vs fp32: max diff {diff:.3f}, log-mel corr {corr:.5f}")
    assert corr > 0.999 and diff < 1.0


def test_vocoder_noise_hoisting_is_exact(pair):
    """Drawing the excitation noise before the forward (for graph capture)
    gives the same waveform as drawing it inside, draw for draw."""
    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    mel = torch.randn(1, 80, 60, generator=torch.Generator().manual_seed(2)) * 2 - 6
    inline = mine.vocoder.vocode(mel, generator=torch.Generator().manual_seed(9))
    noise = mine.vocoder.draw_noise(mel, torch.Generator().manual_seed(9))
    hoisted = mine.vocoder.vocode_with(mel, noise.phase, noise.harmonic, None)
    assert torch.equal(inline[0], hoisted[0]) and torch.equal(inline[1], hoisted[1])
    # with a cache the head of the excitation is the cache
    cache = torch.randn(1, 1, 480 * 8, generator=torch.Generator().manual_seed(3))
    wav, source = mine.vocoder.vocode_with(mel, noise.phase, noise.harmonic, cache)
    assert torch.equal(source[:, :, : 480 * 8], cache) and wav.shape == (1, 480 * 60)
    print(f"[{variant}] hoisted vocoder noise: exact")


def test_encoder_padding_leaves_valid_rows_unchanged(pair):
    """Rows and tokens padded to a bucket, as an encoder region replays a
    batch (zero tokens past each length, rows of length zero), give the same
    encoder output on the valid rows and frames."""
    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    prompt = mine_ref.prompt_tokens[0]
    rows = [torch.cat([prompt, _tokens(mine_ref)[0][:n]]) for n in (13, 7, 21)]
    lens = torch.tensor([r.numel() for r in rows])
    tokens = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    bucket = -(-tokens.shape[1] // 32) * 32
    with torch.no_grad():
        exact_mu, exact_mask = mine.flow_encoder(tokens, lens)
        padded = torch.nn.functional.pad(tokens, (0, bucket - tokens.shape[1], 0, 1))
        mu, mask = mine.flow_encoder(padded, torch.nn.functional.pad(lens, (0, 1)))
    for i, n in enumerate(lens.tolist()):
        diff = (mu[i, :, : 2 * n] - exact_mu[i, :, : 2 * n]).abs().max().item()
        assert diff < 1e-4, f"row {i}: {diff}"
        assert int(mask[i].sum()) == int(exact_mask[i].sum()) == 2 * n
    print(f"[{variant}] bucketed encoder rows match exact")


def _regions_on_cuda(s3gen, variant: str, **regions):
    """The S3Gen node over ``s3gen``, its regions (``vocoder_buckets``,
    ``solve_buckets``, ``encoder_buckets``, ``graph_rows``) captured on this
    GPU as the engine captures them at load (no capture plan: every one).
    Returns the node, its runners by label and the labels in the order they
    replay."""
    from mstar.engine.accelerator_graph_backend import get_accelerator_graph_backend
    from mstar.engine.accelerator_graph_runner import PiecewiseAcceleratorGraphRunner
    from mstar.engine.resources.runner import StepRunner
    from mstar.model.chatterbox.config import ChatterboxConfig
    from mstar.model.chatterbox.submodules import S3GenSubmodule

    config = ChatterboxConfig.from_variant("turbo" if VARIANTS[variant][2] else "chatterbox")
    assert config.generation.n_cfm_timesteps == VARIANTS[variant][3]  # the step count the solve regions run
    node = S3GenSubmodule(
        s3gen, s3_tokenizer=None, config=config, builtin_voice=None, **regions,
    ).requires_grad_(False)  # as the engine loads every node
    device = torch.device("cuda", torch.cuda.current_device())
    pool = get_accelerator_graph_backend(device).graph_pool_handle()
    runners, replayed = {}, []
    for label, region in node.get_piecewise_accelerator_graph_configs(device, torch.float32).items():
        runner = PiecewiseAcceleratorGraphRunner(
            label=label, config=region, resources={}, step_runner=StepRunner({}), device=device,
            autocast_dtype=None, num_slots=1, memory_pool=pool,
        )
        runner.warmup_and_capture(None)
        assert runner.any_graphs and not runner.dropped_shapes
        runner.run = lambda *args, _label=label, _run=runner.run, **kwargs: replayed.append(_label) or _run(
            *args, **kwargs)
        runners[label] = runner
    return node, runners, replayed


def test_graphed_solve_matches_eager_on_cuda(pair):
    """The S3Gen node's encoder and solve regions, captured at rows 1, 2 and
    4 as the engine captures them, give the eager batch's mel for three
    streamed rows of different lengths (padded to four rows, to the token
    bucket and to the frame bucket), each stage a replay of the smallest
    bucket that holds the batch, and a replay is deterministic; with that
    solve bucket left out, the next one up, 64 frames padded behind a zero
    mask, gives the same mel. The eager and the captured run may pick
    different convolution algorithms, so the two agree to rounding rather
    than bit for bit (measured 1e-5 max on an H200 and an MI300X, 2.9e-3
    under the old per-shape graphs on an H100, log-mel scale), far below the
    bf16 estimator's deviation."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    import copy

    from mstar.model.chatterbox.components.s3gen import FlowRow
    from mstar.model.chatterbox.submodules import encoder_region, solve_region

    variant, (ref, mine, ref_dict, mine_ref, n_steps) = pair
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = copy.deepcopy(mine).to("cuda")
    gref = mine_ref.to("cuda")
    tokens = _tokens(mine_ref)[0].to("cuda")
    gen = torch.Generator(device="cuda").manual_seed(4)
    rows = []
    for toks, final in ((tokens, True), (tokens[: NUM_TOKENS - 6], False), (tokens[: NUM_TOKENS - 10], False)):
        noise = torch.randn(1, 80, 2 * (gref.num_prompt_tokens + toks.numel()), device="cuda", generator=gen)
        rows.append(FlowRow(tokens=toks, ref=gref, finalize=final, noise=noise))
    longest = gref.num_prompt_tokens + NUM_TOKENS
    token_bucket = -(-longest // 32) * 32
    frame_bucket = 2 * token_bucket  # the encoder returns its bucket's frames, a multiple of 64
    # the bucket that holds the batch and the next one up: the replay picks the smaller
    node, runners, replayed = _regions_on_cuda(
        gpu, variant, solve_buckets=[frame_bucket, frame_bucket + 64],
        encoder_buckets=[token_bucket, token_bucket + 32], graph_rows=[1, 2, 4],
    )
    eager = gpu.tokens_to_mel_rows(rows, n_timesteps=n_steps, frame_bucket=64)

    def graphed(regions=runners):
        return gpu.tokens_to_mel_rows(
            rows, n_timesteps=n_steps, frame_bucket=64, encoder=functools.partial(node._encode, regions),
            solve=functools.partial(node._flow_solve, regions),
        )

    first, again = graphed(), graphed()
    assert replayed == [encoder_region(token_bucket), solve_region(frame_bucket)] * 2
    # the solve's bucket left out of the plan: the next one up replays, 64 frames padded behind a zero mask
    replayed.clear()
    padded = graphed({label: runner for label, runner in runners.items() if label != solve_region(frame_bucket)})
    assert replayed == [encoder_region(token_bucket), solve_region(frame_bucket + 64)]
    for a, b, c, d in zip(eager, first, again, padded, strict=True):
        assert a.shape == b.shape == d.shape
        for name, got in (("graphed", b), ("a bucket up", d)):
            diff = (a - got).abs().max().item()
            x, y = a.flatten() - a.mean(), got.flatten() - got.mean()
            corr = float((x * y).sum() / (x.norm() * y.norm()))
            print(f"[{variant}] {name} vs eager: max {diff:.3e}, log-mel corr {corr:.6f}")
            assert diff < 2e-2 and corr > 0.99999
        assert torch.equal(b, c), "a replay must be deterministic"


def _vocoder_regions_on_cuda(s3gen, variant: str):
    """The S3Gen node over ``s3gen`` and its vocoder regions (``_regions_on_cuda``):
    the buckets of a streaming server of this S3Gen (``vocoder_buckets``),
    each also without the held-back excitation, not only those a stream's
    first chunk reaches."""
    from mstar.model.chatterbox.chatterbox_model import vocoder_buckets
    from mstar.model.chatterbox.config import ChatterboxConfig

    config = ChatterboxConfig.from_variant("turbo" if VARIANTS[variant][2] else "chatterbox")
    buckets = sorted({frames for frames, _ in vocoder_buckets(config)})
    node, runners, replayed = _regions_on_cuda(
        s3gen, variant, vocoder_buckets=[(frames, cached) for frames in buckets for cached in (False, True)],
    )
    return node, buckets, runners, replayed


def test_graphed_vocoder_matches_eager_on_cuda(pair):
    """The S3Gen node's vocoder regions, every bucket captured as the engine
    captures them at load, give the eager vocoder's waveform: for a whole mel,
    for one off every bucket (65 frames) and for a short one behind the
    held-back excitation, each a replay of the smallest region that holds it.
    Padded, a conv may pick another algorithm, so the two agree to rounding
    rather than bit for bit."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    import copy

    from mstar.model.chatterbox.components.s3gen import FlowRow

    variant, (_, mine, _, mine_ref, n_steps) = pair
    torch.backends.cudnn.allow_tf32 = False
    gpu = copy.deepcopy(mine).to("cuda")
    gref = mine_ref.to("cuda")
    tokens = _tokens(mine_ref)[0].to("cuda")
    noise = torch.randn(1, 80, 2 * (gref.num_prompt_tokens + tokens.numel()), device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(4))
    mel = gpu.tokens_to_mel_rows([FlowRow(tokens=tokens, ref=gref, noise=noise)], n_timesteps=n_steps)[0]
    from mstar.model.chatterbox.components.s3gen_graphs import vocoder_bucket
    from mstar.model.chatterbox.submodules import vocoder_region

    node, buckets, runners, replayed = _vocoder_regions_on_cuda(gpu, variant)
    step = node.config.s3gen_vocoder_frame_bucket
    cache = torch.randn(
        1, 1, node.cache_samples, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5),
    )
    calls = [(mel, None), (mel[..., :65], None), (mel[..., :30], cache)]
    assert mel.shape[-1] <= buckets[-1] and 65 % step and 30 % step

    def vocode(m, c, spectrum=None):
        return gpu.vocode(
            m, generator=torch.Generator(device="cuda").manual_seed(8), cache_source=c, spectrum=spectrum,
        )[0]

    for m, c in calls:
        want = vocode(m, c)
        got = vocode(m, c, functools.partial(node._vocoder_spectrum, runners))
        diff = (want - got).abs().max().item()
        print(f"[{variant}] graphed vocoder vs eager at {m.shape[-1]} frames, cache {c is not None}: max {diff:.3e}")
        assert got.shape == want.shape and diff < 1e-3
    assert replayed == [vocoder_region(vocoder_bucket(m.shape[-1], step), c is not None) for m, c in calls]


def test_embed_reference_matches(pair):
    variant, (ref, mine, _, _, _) = pair
    sr = 24000
    t = torch.arange(3 * sr) / sr
    gen = torch.Generator().manual_seed(11)
    wav24 = 0.3 * torch.sin(2 * math.pi * 220 * t) + 0.15 * torch.sin(2 * math.pi * 660 * t + 0.3)
    wav24 = (wav24 * (0.6 + 0.4 * torch.sin(2 * math.pi * 3 * t)) + 0.02 * torch.randn(len(t), generator=gen)).float()
    with torch.no_grad():
        ref_dict = ref.embed_ref(wav24, sr)
        import torchaudio

        wav16 = torchaudio.functional.resample(wav24[None], sr, 16000)
        tokens16, _ = ref.tokenizer(wav16)
        mine_ref = mine.embed_reference(wav24[None], wav16, tokens16)
    assert torch.equal(mine_ref.prompt_tokens, ref_dict["prompt_token"])
    assert mine_ref.prompt_feat.shape == ref_dict["prompt_feat"].shape
    mel_diff = (mine_ref.prompt_feat - ref_dict["prompt_feat"]).abs().max().item()
    xvec_diff = (mine_ref.embedding - ref_dict["embedding"]).abs().max().item()
    print(f"[{variant}] embed_reference: mel diff {mel_diff:.3e}, x-vector diff {xvec_diff:.3e}, "
          f"tokens {mine_ref.num_prompt_tokens}, mel frames {mine_ref.prompt_feat.shape[1]}")
    assert mel_diff < 1e-4
    assert xvec_diff < 1e-4
