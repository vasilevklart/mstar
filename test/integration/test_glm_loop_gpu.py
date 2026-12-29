"""GLM-5.4 on one GPU at the kernels' shapes (512 + 64 latents, bf16, 128 positions of window, 2048 picks), on random
weights: the eager engine against transformers' ``glm_loop``, and captured decode and prefill graphs against the eager
engine.

The kernels take bf16, so nothing here is exact. The scale is the reference's own: its bf16 run against its fp32 run on
the same weights. Ours has to sit as near the fp32 run as that, and the wrong models further off. A loop layer's second
pass is held to the same alone, on the inputs and latents it had, so no other layer's error can hide in it or add to
it."""
from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections import Counter
from functools import partial
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modular"))

if not torch.cuda.is_available():
    pytest.skip("FlashInfer's MLA kernel and the CUDA graphs need a GPU", allow_module_level=True)
pytest.importorskip("flashinfer")
pytest.importorskip("transformers.models.glm_loop", reason="the reference is transformers' glm_loop (#52355)")

import flashinfer.gemm  # noqa: E402
from inkling2_experts_reference import (  # noqa: E402
    dequant_mxfp8,
    dequant_nvfp4,
    quantize_mxfp8_rows,
    quantize_nvfp4_rows,
)
from safetensors.torch import save_file  # noqa: E402
from transformers.models.glm_loop import modeling_glm_loop as reference_module  # noqa: E402

from mstar.engine.resources.attn.flashinfer_mla import flashinfer_mla_supports  # noqa: E402
from mstar.engine.resources.dsa import trtllm_mla  # noqa: E402
from mstar.engine.resources.kv import manager as kv_mod  # noqa: E402
from mstar.model.glm52.components.moe import _DECODE_MAX_TOKENS  # noqa: E402
from mstar.model.glm_loop import submodules  # noqa: E402
from mstar.model.glm_loop.config import (  # noqa: E402
    INDEX_KEYS,
    KV,
    KV_LOOP_SWA,
    GlmLoopModelConfig,
    GlmLoopVisionConfig,
)
from mstar.model.glm_loop.glm_loop_model import GlmLoopModel  # noqa: E402
from mstar.model.glm_loop.tests.testing import (  # noqa: E402
    LoopEngine,
    SecondPasses,
    checkpoint_tensors,
    compare,
    grow_media_kwargs,
    load_reference,
    media_prompt,
    mtp_tensors,
    quantized_checkpoint,
    reference_in,
    reference_logits,
    reference_model,
    rmse,
)
from mstar.platforms import current_platform  # noqa: E402
from mstar.utils import mla_prep  # noqa: E402
from mstar.utils.fp8_block import dequantize_fp8_block_weight, quantize_fp8_block_weight  # noqa: E402

DEVICE = "cuda:0"
WINDOW, TOPK = 128, 2048
# ours may sit this many times as far from the fp32 reference as the bf16 reference does
BAR = 1.25


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture(autouse=True)
def _no_transfer(monkeypatch):
    monkeypatch.setattr(kv_mod, "KVTransferManager", _StubTransfer)


def _config(**overrides) -> GlmLoopModelConfig:
    """The reduced stack at the latent, rope and index shapes the kernels are built for."""
    config = GlmLoopModelConfig.reduced(**{**dict(
        dtype=torch.bfloat16, hidden_size=256, num_attention_heads=8, q_lora_rank=128, kv_lora_rank=512,
        qk_nope_head_dim=64, qk_rope_head_dim=64, v_head_dim=64, mrope_section=(8, 12, 12), rope_theta=8_000_000.0,
        index_head_dim=128, index_n_heads=16, loop_swa_window=WINDOW, index_topk=TOPK, max_seq_len=4096,
        moe_intermediate_size=128,
    ), **overrides})
    assert flashinfer_mla_supports(config.kv_lora_rank, config.qk_rope_head_dim)
    return config


@pytest.fixture(scope="module")
def reference():
    """The reference in fp32 and in bf16, and its weights under the checkpoint's names."""
    model = reference_model(_config(), for_bf16=True).to(DEVICE)
    return model, reference_in(model, torch.bfloat16), [(k, v.cpu()) for k, v in checkpoint_tensors(model)]


def _ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(seed))


def _engine(config, weights, **kwargs) -> LoopEngine:
    return LoopEngine(config, iter(weights), device=DEVICE, page_size=128, max_num_pages=128, **kwargs)


def _poison(engine: LoopEngine) -> None:
    """Make every latent of both pools NaN, before any request writes one."""
    for pool in (KV, KV_LOOP_SWA):
        engine.engine._resources[pool].kv_cache.tensor.fill_(float("nan"))


@pytest.fixture(params=["trtllm", "flashinfer"])
def backend(request, monkeypatch) -> str:
    """The kernel that attends the picks and the loop's window: TRT-LLM's, on the GPUs it is built for, and
    FlashInfer's, which serves everywhere else and where TRT-LLM's doesn't load."""
    if request.param == "flashinfer":
        monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: "the test leaves it out")
    elif current_platform.cuda_capability(DEVICE) not in ((10, 0), (10, 3)):
        pytest.skip("TRT-LLM's sparse MLA runs on SM100 and SM103")
    return request.param


def _assert_attends_on(engine: LoopEngine, backend: str) -> None:
    """``backend`` runs in ``engine``. Where TRT-LLM's kernel doesn't load, a warning is all that says so."""
    chosen = {name: resource._trtllm for name, resource in engine.engine._resources.items()
              if hasattr(resource, "_trtllm")}
    assert len(chosen) == 2 and set(chosen.values()) == {backend == "trtllm"}, chosen


def _against(name: str, ours: torch.Tensor, fp32: torch.Tensor, bf16: torch.Tensor) -> float:
    """Print ours against both references, and return its distance from the fp32 one in units of the bf16 one's."""
    spread = rmse(bf16, fp32)
    ratio = rmse(ours, fp32) / spread
    a, b, own = compare(ours, fp32), compare(ours, bf16), compare(bf16, fp32)
    print(f"PARITY | {name} | rows {a.rows} | rmse ours-fp32 {rmse(ours, fp32):.3e}, ours-bf16 {rmse(ours, bf16):.3e}, "
          f"reference bf16-fp32 {spread:.3e} | ratio {ratio:.3f} | max_abs {a.max_abs:.3f}/{b.max_abs:.3f}/"
          f"{own.max_abs:.3f} | min_cos {a.min_cos:.6f}/{b.min_cos:.6f}/{own.min_cos:.6f} | argmax "
          f"{a.argmax:.4f}/{b.argmax:.4f}/{own.argmax:.4f}")
    return ratio


def _run(engine: LoopEngine, ids: torch.Tensor, prompt: int, chunk: int | None = None) -> torch.Tensor:
    engine.prefill({1: ids[:prompt]}, chunk=chunk)
    engine.feed({1: ids[prompt:]})
    return engine.logits(1)


CASES = {
    "decode across the window": (300, 100, None),
    "prefill across the window": (1024, 1024, None),
    "decode across the picks": (2080, 2030, None),
    "prefill past the picks": (2600, 2600, None),
    "chunked prefill past the picks": (2600, 2600, 700),
}


@pytest.mark.parametrize("case", CASES)
def test_the_engine_matches_the_reference(reference, case):
    fp32, bf16, weights = reference
    n, prompt, chunk = CASES[case]
    ids = _ids(n, seed=n)
    ours = _run(_engine(_config(), weights), ids, prompt, chunk)
    assert _against(case, ours, reference_logits(fp32, ids), reference_logits(bf16, ids)) < BAR


@pytest.mark.parametrize("chunk", [None, 90])
def test_a_media_prompt_matches_the_reference(reference, chunk):
    fp32, bf16, weights = reference
    config = _config()
    vision = GlmLoopVisionConfig.reduced(config.hidden_size)
    spec = [5, ("image", 16, 24), 7, ("video", 3, 8, 12), 40]
    ids, media, kwargs = media_prompt(config, vision, fp32, spec)
    # both references take the fp32 tower's rows, as ours does, so the towers' own rounding stays out of the scale
    rows, tower = media.embeds, bf16.model.visual.forward
    tail = _ids(60, seed=8)
    engine = _engine(config, weights, vision=True)
    engine.prefill({1: ids}, chunk=chunk, media={1: media})
    engine.feed({1: tail})
    whole, grown = torch.cat([ids, tail]), grow_media_kwargs(kwargs, len(tail))
    counts = {kind: int(grown[f"{kind}_grid_thw"].prod(-1).sum()) // vision.spatial_merge_size ** 2
              for kind in ("image", "video")}
    given = iter(rows.split([counts["image"], counts["video"]]))

    def held(*args, **kwargs):
        out = tower(*args, **kwargs)
        out.pooler_output = next(given).to(torch.bfloat16)
        return out

    bf16.model.visual.forward = held
    try:
        rough = reference_logits(bf16, whole, **grown)
    finally:
        bf16.model.visual.forward = tower
    ratio = _against(f"image and video, chunk {chunk}", engine.logits(1), reference_logits(fp32, whole, **grown), rough)
    assert ratio < BAR


# -- one second pass -------------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES)
def test_each_second_pass_is_one_softmax_over_both_banks(reference, case):
    """`GlmLoopMLAAttention`'s second pass, both kernels' reads and their merge, against fp64 on what it was given. The
    scale is that fp64 pass with every step's result rounded to bf16. The three wrong passes are the fp64 one's."""
    fp32, _, weights = reference
    n, prompt, chunk = CASES[case]
    engine = _engine(_config(), weights)
    passes = SecondPasses(engine, 1)
    _run(engine, _ids(n, seed=n), prompt, chunk)
    wrong = {"window 127": {"window": 127}, "window 129": {"window": 129}, "overlap counted once": {"once": True}}
    ratios = {}
    for layer in passes.layers:
        ours, picked = passes.out(layer), passes.picked(layer)
        exact = passes.expected(layer, fp32, picked)
        spread = rmse(passes.expected(layer, fp32, picked, rounded=True), exact)
        ratios[layer] = [rmse(ours, exact) / spread] + [
            rmse(ours, passes.expected(layer, fp32, picked, **how)) / spread for how in wrong.values()]
        print(f"PARITY | second pass of layer {layer}, {case} | rows {len(ours)}, picking {int(picked[-1].sum())} | "
              f"output rms {float(exact.pow(2).mean().sqrt()):.3e}, bf16 rmse {spread:.3e} | ratio "
              f"{ratios[layer][0]:.3f}, max_abs {float((ours - exact).abs().max()):.3e} | "
              + ", ".join(f"CONTROL {name} {r:.3f}" for name, r in zip(wrong, ratios[layer][1:], strict=True)))
    assert max(r[0] for r in ratios.values()) < BAR
    assert min(min(r[1:]) for r in ratios.values()) > 2 * BAR


# -- what the scale tells apart -------------------------------------------------------------------

def _no_gates(engine: LoopEngine) -> None:
    engine.lm.model.damp = lambda cycle, hidden: hidden.new_ones(hidden.shape[0], 1)


@pytest.mark.parametrize("wrong", ["damp gates off", "overlap counted once", "window 127", "window 129"])
def test_a_wrong_model_is_refused(reference, wrong, monkeypatch):
    """The weights make each of these visible above bf16's rounding (`reference_model`'s ``for_bf16``). They were chosen
    by comparing wrong variants of the reference with the reference, never with our output."""
    fp32, bf16, weights = reference
    ids = _ids(600, seed=11)
    config = _config()
    if wrong.startswith("window"):
        config = dataclasses.replace(config, loop_swa_window=int(wrong.split()[1]))
    engine = _engine(config, weights)
    if wrong == "damp gates off":
        _no_gates(engine)
    ours = _run(engine, ids, 500)
    if wrong == "overlap counted once":
        forward = reference_module.GlmLoopAttention.forward

        def once(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
            if kwargs.get("loop_prefix_key_values") is not None:
                closed = torch.finfo(attention_mask.dtype).min
                attention_mask = attention_mask.masked_fill(kwargs["loop_window_mask"] == 0, closed)
            return forward(self, hidden_states, position_embeddings=position_embeddings,
                           attention_mask=attention_mask, **kwargs)

        monkeypatch.setattr(reference_module.GlmLoopAttention, "forward", once)
    ratio = _against(f"CONTROL {wrong}", ours, reference_logits(fp32, ids), reference_logits(bf16, ids))
    assert ratio > 2 * BAR


# -- captured graphs ------------------------------------------------------------------------------

def _sampled_against_eager(
    name: str, captured: LoopEngine, eager: LoopEngine, rid: int, fp32, ids, wrong: bool = False, **media,
) -> None:
    at, ours = captured.sampled(rid)
    at_eager, plain = eager.sampled(rid)
    assert torch.equal(at, at_eager)
    whole = reference_logits(fp32, ids, **media).cpu()[at]
    a = compare(ours, plain)
    far, near = rmse(ours, whole), rmse(plain, whole)
    print(f"PARITY | {name} | rows {a.rows} | replay-eager rmse {rmse(ours, plain):.3e}, max_abs {a.max_abs:.3f}, "
          f"min_cos {a.min_cos:.6f}, argmax {a.argmax:.4f} | to fp32 reference: replay {far:.3e}, eager {near:.3e}")
    assert far > 2 * BAR * near if wrong else far < BAR * near


@pytest.mark.parametrize("compiled", [False, True])
def test_one_decode_graph_replays_across_the_window_and_the_picks(reference, compiled):
    """A pair of requests on one captured batch: one decoded from inside the window past it and off its first page, the
    other from under ``index_topk`` past it."""
    fp32, _, weights = reference
    config = _config(graph_compile=compiled, prefill_capture_batch_sizes=[1])
    a, b = _ids(300, seed=21), _ids(2200, seed=22)
    engines = {}
    for name, capture in (("eager", None), ("captured", ([2], [32]))):
        engine = engines[name] = _engine(config, weights, capture=capture)
        engine.prefill({1: a[:100]})
        engine.prefill({2: b[:2000]})
        engine.feed({1: a[100:], 2: b[2000:]})
    replays = engines["captured"].replays
    assert replays[:2] == [None, None] and None not in replays[2:], "a decode step ran eager"
    # one graph a slot, whatever the lengths
    assert len({bucket for bucket, _ in replays[2:]}) == 1
    for rid, ids, what in ((1, a, "100->300 (window)"), (2, b, "2000->2200 (picks)")):
        _sampled_against_eager(f"replayed decode {what}, compiled {compiled}", engines["captured"], engines["eager"],
                               rid, fp32, ids)


@pytest.mark.parametrize("n", [200, 2200])
def test_a_prefill_graph_replays_across_the_window_and_the_picks(reference, n):
    """Prompts past the window, and past ``index_topk``, in a padded bucket, then decoded on from what it wrote."""
    fp32, _, weights = reference
    config = _config(graph_compile=False, prefill_capture_batch_sizes=[1])
    ids = _ids(n + 20, seed=n)
    engines = {}
    for name, capture in (("eager", None), ("captured", ([1], [256, 2304]))):
        engine = engines[name] = _engine(config, weights, capture=capture)
        engine.prefill({1: ids[:n]})
        engine.feed({1: ids[n:]})
    replays = engines["captured"].replays
    assert None not in replays and replays[0][0].num_tokens == (256 if n == 200 else 2304)
    _sampled_against_eager(f"replayed prefill {n} then decode", engines["captured"], engines["eager"], 1, fp32, ids)


def _media_prompts(fp32, *specs: list) -> tuple[dict, dict, dict]:
    """A request per spec: its ids, its media, and the reference's keyword arguments."""
    config = _config()
    vision = GlmLoopVisionConfig.reduced(config.hidden_size)
    made = {rid: media_prompt(config, vision, fp32, spec, seed=rid) for rid, spec in enumerate(specs, 1)}
    return tuple({rid: each[i] for rid, each in made.items()} for i in range(3))


def _refuse_host_syncs(engine: LoopEngine) -> None:
    """Have a step's `preprocess` raise where it waits for the GPU. In a captured forward the capture itself does."""
    preprocess = engine.node.preprocess

    def checked(*args, **kwargs):
        torch.cuda.set_sync_debug_mode("error")
        try:
            return preprocess(*args, **kwargs)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    engine.node.preprocess = checked


IMAGE_AND_VIDEO, IMAGE = [5, ("image", 16, 24), 7, ("video", 3, 8, 12), 40], [9, ("image", 32, 24), 30]
# past index_topk
LARGE_IMAGE = [300, ("image", 64, 96), 380]


@pytest.mark.parametrize("specs, rows, bucket, compiled, wrong", [
    ([IMAGE_AND_VIDEO, IMAGE], 4, 512, False, False), ([IMAGE_AND_VIDEO, IMAGE], 4, 512, True, False),
    ([LARGE_IMAGE], 1, 2304, False, False), ([IMAGE_AND_VIDEO, IMAGE], 4, 512, False, True),
], ids=["two of four rows", "two of four rows, compiled", "past the picks", "CONTROL text positions"])
def test_a_media_prefill_graph_replays_the_towers_rows_at_their_positions(
    reference, monkeypatch, specs, rows, bucket, compiled, wrong,
):
    """Prompts with an image or a video in one padded bucket, then decoded on from what it wrote."""
    fp32, _, weights = reference
    prompts, media, kwargs = _media_prompts(fp32, *specs)
    tails = {rid: _ids(20, seed=40 + rid) for rid in prompts}
    config = _config(graph_compile=compiled, prefill_capture_batch_sizes=[rows])
    engines = {}
    for name, capture in (("eager", None), ("captured", ([len(prompts)], [bucket]))):
        engine = engines[name] = _engine(config, weights, vision=True, capture=capture)
        if capture:
            _refuse_host_syncs(engine)
            if wrong:
                monkeypatch.setattr(submodules, "mrope_position_ids", lambda planned, inputs: planned[
                    :sum(row.input_seq_len for row in inputs)].float().expand(3, -1))
        engine.prefill(prompts, media=media)
        engine.feed(tails)
    replays = engines["captured"].replays
    assert None not in replays and (replays[0][0].bs, replays[0][0].num_tokens) == (rows, bucket)
    for rid, ids in prompts.items():
        _sampled_against_eager(
            f"replayed media prefill, request {rid}, compiled {compiled}, wrong {wrong}", engines["captured"],
            engines["eager"], rid, fp32, torch.cat([ids, tails[rid]]), wrong, **grow_media_kwargs(kwargs[rid], 20))


# -- mixed steps ----------------------------------------------------------------------------------

# where each chunk of the prompt that joins the decode rows ends: its first chunk, one far past the window, one across
# the picks and one past them, in padded buckets of two lengths
CHUNK_ENDS = (200, 1200, 2100, 2600)


def _beside_decode(engine: LoopEngine, mixed: bool = True) -> dict[int, torch.Tensor]:
    """Two requests decode, across the window's edge and across ``index_topk``, while a prompt of 2600 prefills in
    chunks: in the same steps when ``mixed``, else each in steps of its own. Then the three decode together. Returns the
    tokens each ran."""
    tail = 12
    ids = {1: _ids(126 + len(CHUNK_ENDS) + tail, seed=41), 2: _ids(2046 + len(CHUNK_ENDS) + tail, seed=42),
           3: _ids(CHUNK_ENDS[-1] + tail, seed=43)}
    held = {1: 126, 2: 2046}
    for rid, n in held.items():
        engine.prefill({rid: ids[rid][:n]})
    for i, end in enumerate(CHUNK_ENDS):
        tokens = {rid: int(ids[rid][n + i]) for rid, n in held.items()}
        chunk = {3: (ids[3][:CHUNK_ENDS[-1]], (0, *CHUNK_ENDS)[i], end)}
        if mixed:
            engine.mixed(tokens, chunk)
        else:
            engine.decode(tokens)
            engine.mixed({}, chunk)
    engine.feed({rid: whole[-tail:] for rid, whole in ids.items()})
    return ids


def test_a_mixed_step_matches_the_reference_as_its_rows_own_steps_do(reference):
    fp32, bf16, weights = reference
    engines = {mixed: _engine(_config(), weights) for mixed in (True, False)}
    for mixed, engine in engines.items():
        ids = _beside_decode(engine, mixed)
    for rid, whole in ids.items():
        want, near = reference_logits(fp32, whole), reference_logits(bf16, whole)
        ratios = {mixed: _against(f"request {rid}, {'mixed' if mixed else 'separate'} steps", engine.logits(rid), want,
                                  near) for mixed, engine in engines.items()}
        apart = compare(engines[True].logits(rid), engines[False].logits(rid))
        print(f"PARITY | request {rid}, mixed against separate steps | max_abs {apart.max_abs:.3f}, min_cos "
              f"{apart.min_cos:.6f}, argmax {apart.argmax:.4f}")
        assert max(ratios.values()) < BAR


@pytest.mark.parametrize("score_rows", [None, 100])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_mixed_graph_replays_across_the_window_and_the_picks(reference, compiled, score_rows):
    """A captured mixed step takes any chunk, its later ones too, beside decode rows anywhere in the serving window.
    ``score_rows`` holds a selection's launches to that many rows, as a longer window's score buffer does."""
    fp32, _, weights = reference
    config = _config(graph_compile=compiled, prefill_capture_batch_sizes=[1])
    engines = {}
    for name, capture in (("eager", None), ("captured", ([4], [32]))):
        engine = engines[name] = _engine(config, weights, capture=capture, capture_mixed=([4], [256, 1024]),
                                         score_bytes=score_rows and 4 * config.max_seq_len * score_rows)
        ids = _beside_decode(engine)
    replays = engines["captured"].replays
    # the prompts past the one prefill bucket run eager
    assert replays[:2] == [None, None] and None not in replays[2:], "a mixed or decode step ran eager"
    mixed = [bucket for bucket, _ in replays[2:2 + len(CHUNK_ENDS)]]
    assert {bucket.graph_walk for bucket in mixed} == {"mixed"}
    assert [bucket.num_tokens for bucket in mixed] == [256, 1024, 1024, 1024]
    for rid, whole in ids.items():
        _sampled_against_eager(f"replayed mixed steps, request {rid}, compiled {compiled}, score rows {score_rows}",
                               engines["captured"], engines["eager"], rid, fp32, whole)


def test_a_full_mixed_bucket_replays_its_eager_step_bit_for_bit(reference):
    """With no padding the kernels see the eager step's shape, and with every row past the picks the eager step picks,
    as a captured one always does."""
    _, _, weights = reference
    config = _config(graph_compile=False, prefill_capture_batch_sizes=[1])
    held, chunk, steps = {1: 2060, 2: 2100, 3: 2150}, 254, 3
    ids = {rid: _ids(n + (chunk if rid == 3 else 1) * steps, seed=50 + rid) for rid, n in held.items()}
    engines = {}
    for name, capture in (("eager", None), ("captured", ([1], [32]))):
        engine = engines[name] = _engine(config, weights, capture=capture, capture_mixed=([3], [256]))
        for rid, n in held.items():
            engine.mixed({}, {rid: (ids[rid] if rid == 3 else ids[rid][:n], 0, n)})
        for i in range(steps):
            engine.mixed({rid: int(ids[rid][held[rid] + i]) for rid in (1, 2)},
                         {3: (ids[3], held[3] + i * chunk, held[3] + (i + 1) * chunk)})
    assert [replay is None for replay in engines["captured"].replays] == [True] * 3 + [False] * steps
    for rid in held:
        (at, replayed), (at_eager, eager) = (engines[name].sampled(rid) for name in ("captured", "eager"))
        assert torch.equal(at, at_eager) and torch.equal(replayed, eager), rid


def test_a_captured_mixed_step_reads_no_entry_nobody_wrote(reference, backend):
    """Most rows of a mixed step hold fewer entries than their plan has slots, and TRT-LLM's kernel loads what a slot
    past a row's length names. Over pools of NaN a replay gives the bits it gives over clean ones."""
    _, _, weights = reference
    config, engines = _config(graph_compile=False, prefill_capture_batch_sizes=[1]), {}
    for poisoned in (False, True):
        engine = engines[poisoned] = _engine(config, weights, capture=([4], [32]), capture_mixed=([4], [256, 1024]))
        _assert_attends_on(engine, backend)
        if poisoned:
            _poison(engine)
        ids = _beside_decode(engine)
        assert None not in engine.replays[2:], "a mixed or decode step ran eager"
    for rid in ids:
        clean, got = (engines[poisoned].sampled(rid)[1] for poisoned in (False, True))
        assert torch.isfinite(got).all() and torch.equal(got, clean), rid


# -- MTP ------------------------------------------------------------------------------------------

REPLY = 40


@pytest.fixture(scope="module")
def drafting(reference):
    """The reference's weights with an MTP layer's after them."""
    fp32, _, weights = reference
    return weights + [(name, tensor.cpu()) for name, tensor in mtp_tensors(fp32, _config())]


def _share_kernels(engine: LoopEngine, prompts: dict) -> bool:
    """Whether an eager decode step of ``prompts`` attends on the captured one's kernels. Within the picks an eager step
    attends every entry on FlashInfer's dense plan, and a captured one its picks, on Blackwell through TRT-LLM's."""
    return not engine.engine._resources[INDEX_KEYS]._trtllm or min(map(len, prompts.values())) > TOPK


def _assert_plain_picks(name: str, plain: LoopEngine, prompts: dict, replies: dict, margin: float = 0.25,
                        share: float = 0.1, media: dict | None = None) -> None:
    """Each token of ``replies`` is plain decode's own pick after the same tokens. The two run kernels of other batch
    sizes, which may read a near tie apart: a token off the pick has to sit within ``margin`` of it, in log
    probability, and at most ``share`` of them are."""
    for rid, ids in prompts.items():
        reply = torch.tensor(replies[rid])
        plain.prefill({rid: ids}, media=media and {rid: media[rid]})
        plain.feed({rid: reply[:-1]})
        logits = plain.sampled(rid)[1].log_softmax(-1)
        gaps = logits.max(-1).values - logits.gather(1, reply[:, None])[:, 0]
        print(f"PARITY | {name}, request {rid} | {len(reply)} tokens, {int((gaps > 0).sum())} off plain decode's pick, "
              f"by at most {float(gaps.max()):.3f}")
        assert gaps.max() < margin and (gaps > 0).float().mean() < share


@pytest.mark.parametrize("k, compiled", [(1, False), (3, False), (3, True)])
def test_one_verify_graph_replays_across_the_window_and_the_picks(reference, drafting, k, compiled):
    """A verify step is one graph: the draft passes, the stack over the block, the verdict, both pools' settles and the
    seed. Its replays give an eager node's replies, on a pair of requests, one that decodes past the window and off its
    first pages and one past ``index_topk``, with the prompts in a captured bucket too. Each step's first draft is
    right, so blocks are kept in part. So do replays on two slots, each planned before the last one's run is read."""
    _, _, weights = reference
    prompts = {1: _ids(110, seed=31), 2: _ids(2030, seed=32)}
    config = _config(graph_compile=compiled, prefill_capture_batch_sizes=[2], mtp_num_draft_tokens=k)
    first = _engine(_config(), weights, sampler="own").generate(prompts, REPLY)
    print("REPLY |", {rid: (len(set(reply)), reply[:12]) for rid, reply in first.items()})
    assert all(len(set(reply)) > 2 for reply in first.values()), "a degenerate reply"
    replies, kept = {}, {}
    for name, capture in (("eager", None), ("captured", ([2], [2304])), ("ahead", ([2], [2304]))):
        engine = _engine(config, drafting, capture=capture, sampler="own")
        replies[name] = engine.generate(prompts, REPLY, first_drafts=first, ahead=name == "ahead")
        kept[name] = engine.node.sampler.spec.accepted
        assert [replay is None for replay in engine.replays] == [capture is None] * len(engine.replays)
    assert {slot for _, slot in engine.replays} == {0, 1}, "the steps ahead shared one slot"
    assert set(engine.in_flight) == {("decode", True)}, "a step had ended before the host went on"
    assert min(kept.values()) > REPLY // 2, kept
    assert replies["ahead"] == replies["captured"]
    if not compiled:
        assert replies["captured"] == replies["eager"]
    for name, reply in replies.items():
        _assert_plain_picks(f"{name} MTP, k {k}, compiled {compiled}", _engine(_config(), weights), prompts, reply)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_a_chunk_graph_replays_across_the_window_and_the_picks(reference, drafting, k, compiled):
    """Every part of a long prompt replays a graph, the first too under MTP: its rows pick over the keys the parts
    before it wrote, and its last row pairs with the next part's first token. A short prompt shares two steps."""
    _, _, weights = reference
    config = _config(graph_compile=compiled, prefill_capture_batch_sizes=[2], mtp_num_draft_tokens=k)
    prompts, runs = {1: _ids(900, seed=61), 2: _ids(2600, seed=62)}, {}
    for name, capture in (("eager", None), ("captured", ([2], [1500]))):
        engine = _engine(config, drafting if k else weights, capture=capture, capture_mixed=([], [512, 1500]),
                         sampler="own")
        runs[name] = engine.generate(prompts, REPLY, chunk=700), {rid: engine.seed(rid) for rid in prompts if k}
        assert [replay is None for replay in engine.replays] == [capture is None] * len(engine.replays)
    # without MTP a prompt's first part is whole as far as its own capture goes
    walks = [bucket.graph_walk for bucket, _ in engine.replays[:4]]
    assert walks == ["chunk" if k else "prefill", "chunk", "chunk", "chunk"]
    for name, (replies, _) in runs.items():
        _assert_plain_picks(f"{name} chunks, k {k}, compiled {compiled}", _engine(_config(), weights), prompts, replies)
    for rid, (hidden, draft) in runs["captured"][1].items():
        eager_hidden, eager_draft = runs["eager"][1][rid]
        if runs["captured"][0][rid] == runs["eager"][0][rid]:
            assert draft == eager_draft and float((hidden - eager_hidden).norm() / eager_hidden.norm()) < 0.05, rid


@pytest.mark.parametrize("k, chunks, fp8_kv", [
    (1, [], False), (1, [1024], False), (3, [1024], False), (3, [1024], True),
], ids=["eager chunks", "captured", "captured", "captured over fp8 latents"])
def test_verify_graphs_replay_ahead_beside_a_prompt_that_arrives(reference, drafting, backend, k, chunks, fp8_kv):
    """A prompt prefills past the picks in steps of its own between verify steps, then decodes with the rest. The GPU
    has each of them still to run when the next verify step is planned. One reply ends before the others, so its row is
    in a step planned before that was known. The pools start as NaN, so an entry a verify step dropped, or one past a
    row's length, can't pass for a token's. FlashInfer's kernel reads no fp8 latents, so there they stay in bf16."""
    _, _, weights = reference
    prompts, arriving = {1: _ids(110, seed=31), 2: _ids(2030, seed=32)}, {3: _ids(2600, seed=36)}
    first = _engine(_config(), weights, sampler="own", fp8_kv=fp8_kv).generate({**prompts, **arriving}, REPLY)
    config, replies = _config(graph_compile=False, prefill_capture_batch_sizes=[2], mtp_num_draft_tokens=k), {}
    budget = {1: REPLY, 2: REPLY // 2 + 1, 3: REPLY}
    for poisoned in (False, True):
        engine = _engine(
            config, drafting, capture=([2, 4], [2304]), capture_mixed=([], chunks), sampler="own", fp8_kv=fp8_kv)
        _assert_attends_on(engine, backend)
        latents = engine.engine._resources[KV].kv_cache.tensor.dtype
        assert latents == (torch.float8_e4m3fn if fp8_kv and backend == "trtllm" else torch.bfloat16)
        # TRT-LLM's kernels take rows the graph lays out, so no plan waits for the last step's counts
        assert engine.engine.admit_awaits_counts("LLM") is (backend == "flashinfer")
        if poisoned:
            _poison(engine)
        replies[poisoned] = engine.generate(
            prompts, budget, first_drafts=first, ahead=True, arriving=arriving, chunk=700)
        assert {rid: len(reply) for rid, reply in replies[poisoned].items()} == budget
        # an eager chunk waits for the GPU itself
        in_flight = [step for step in engine.in_flight if chunks or step[0] == "decode"]
        assert set(in_flight) == {(walk, True) for walk in (("decode", "prefill") if chunks else ("decode",))}
        decodes = [replay for replay in engine.replays if replay is not None and replay[0].graph_walk == "decode"]
        # with no captures of their own the prompts' chunks run eager, 3 and then 4, and no verify step does
        assert engine.replays.count(None) == (0 if chunks else 3 + 4)
        assert {bucket.bs for bucket, _ in decodes} == {2, 4}
        assert engine.node.sampler.spec.accepted > REPLY // 2
        assert all(torch.isfinite(engine.seed(rid)[0]).all() for rid in replies[poisoned])
    assert replies[True] == replies[False]
    _assert_plain_picks(f"MTP ahead beside a prompt, k {k}, fp8 latents {fp8_kv}",
                        _engine(_config(), weights, fp8_kv=fp8_kv), {**prompts, **arriving}, replies[True])


@pytest.mark.parametrize("bucket, temperature", [(1, 1.0), (2, 0.0)], ids=["drawn", "padded"])
def test_a_captured_verify_step_draws_and_seeds_as_an_eager_one(drafting, bucket, temperature):
    """On the MTP layer's own drafts. A replay of the eager step's own shape is that step bit for bit: the same draws at
    temperature 1, and the same seed after the last. In a bucket of two, a padding row beside the request writes none
    of its seed. There the kernels round as they do for any two rows, which a draw can turn on, so the reply is
    greedy. The prompt is past the picks, where both engines attend on one kernel (`_share_kernels`)."""
    config = _config(graph_compile=False, prefill_capture_batch_sizes=[1], mtp_num_draft_tokens=3)
    prompts, runs = {5: _ids(TOPK + 64, seed=33)}, {}
    for name, capture in (("eager", None), ("captured", ([bucket], [TOPK + 64]))):
        engine = _engine(config, drafting, capture=capture, sampler="own")
        runs[name] = engine.generate(prompts, REPLY, temperature=temperature)[5], *engine.seed(5)
        assert [replay is None for replay in engine.replays] == [capture is None] * len(engine.replays)
    (reply, hidden, draft), (eager_reply, eager_hidden, eager_draft) = runs["captured"], runs["eager"]
    assert reply == eager_reply and draft == eager_draft
    assert float((hidden - eager_hidden).norm() / eager_hidden.norm()) <= (0 if bucket == 1 else 0.05)


@pytest.mark.parametrize("k, specs, rows, spare", [
    (0, [IMAGE_AND_VIDEO, IMAGE], 2, 0), (0, [LARGE_IMAGE], 1, 0),
    (1, [IMAGE_AND_VIDEO, IMAGE], 2, 0), (1, [LARGE_IMAGE], 1, 0), (1, [IMAGE_AND_VIDEO, IMAGE], 4, 40),
], ids=["filled", "past the picks", "MTP, filled", "MTP, past the picks", "MTP, padded"])
def test_a_captured_media_prompt_replies_and_seeds_as_an_eager_one(reference, drafting, k, specs, rows, spare):
    """In a bucket its prompts fill, the replay is the eager step bit for bit: the MTP seed and the first token, and the
    reply where the decode steps after it share the eager ones' kernels (`_share_kernels`). Where they don't, the reply
    is plain decode's own but for near ties. A padded one may round as kernels of other shapes do, so only its seed is
    compared, to within 5%."""
    fp32, _, weights = reference
    prompts, media, _ = _media_prompts(fp32, *specs)
    bucket = sum(map(len, prompts.values())) + spare
    config = _config(graph_compile=False, prefill_capture_batch_sizes=[rows], mtp_num_draft_tokens=k)
    replies, seeds = {}, {}
    for name, capture in (("eager", None), ("captured", ([1, 2], [bucket]))):
        engine = _engine(config, drafting if k else weights, vision=True, capture=capture, sampler="own")
        # the prompt step alone, under ids of its own, leaves the seed it wrote
        alone = {rid + 10: ids for rid, ids in prompts.items()}
        first = engine.generate(alone, 1, media={rid: media[rid - 10] for rid in alone})
        seeds[name] = {rid: engine.seed(rid) for rid in alone} if k else {}
        replies[name] = first, engine.generate(prompts, REPLY, media=media)
        assert [replay is None for replay in engine.replays] == [capture is None] * len(engine.replays)
    assert all(len(set(reply)) > 2 for reply in replies["eager"][1].values()), "a degenerate reply"
    for rid, (hidden, draft) in seeds["eager"].items():
        replayed, replayed_draft = seeds["captured"][rid]
        off = float((replayed - hidden).norm() / hidden.norm())
        print(f"PARITY | media prompt's seed, request {rid}, {spare} spare rows | off by {off:.3e}")
        assert off <= (0.05 if spare else 0) and (spare or replayed_draft == draft)
    if spare:
        return
    assert replies["captured"][0] == replies["eager"][0]
    if _share_kernels(engine, prompts):
        assert replies["captured"][1] == replies["eager"][1]
    for name, (_, reply) in replies.items():
        _assert_plain_picks(f"{name} media prompts, k {k}", _engine(_config(), weights, vision=True), prompts, reply,
                            media=media)


# -- the MXFP8 and NVFP4 checkpoints --------------------------------------------------------------

def _as_quantized(x: torch.Tensor, weight_format: str) -> torch.Tensor:
    """``x``'s rows as the format's kernels see them: quantized, and what that stands for."""
    rows = x.reshape(-1, x.shape[-1])
    if weight_format == "fp8":
        # e4m3 with a scale per 128 values of a row, which maps the largest to 448
        out = dequantize_fp8_block_weight(*quantize_fp8_block_weight(rows, (1, 128)), (1, 128), torch.float32)
    elif weight_format == "mxfp8":
        values, scales = quantize_mxfp8_rows(rows)
        out = dequant_mxfp8(values[None], scales[None])[0]
    else:
        values, scales, amax = quantize_nvfp4_rows(rows)
        out = dequant_nvfp4(values[None], scales[None], torch.ones(1, device=x.device))[0] * (amax / 1536)[:, None]
    return out.to(x.dtype).view(x.shape)


def _quantize_activations(reference, weight_format: str, dense_bf16: bool = False) -> None:
    """Make the reference's experts quantize their activations, and under MXFP8 its dense linears theirs, but where
    ``dense_bf16`` runs those from bf16 weights. Block fp8's decode kernels take bf16 activations, so there the first
    ``reference.prompt_rows`` rows alone are quantized, those of prompt steps past `_DECODE_MAX_TOKENS` rows."""
    reference.prompt_rows = None

    def quantized(x, at):
        out = _as_quantized(x, weight_format)
        return out if reference.prompt_rows is None else torch.where((at < reference.prompt_rows)[:, None], out, x)

    def experts(self, hidden, ids, weights):
        out, rows = torch.zeros_like(hidden), quantized(hidden, torch.arange(len(hidden), device=hidden.device))
        for expert in ids.unique().tolist():
            token, slot = torch.where(ids == expert)
            gate, up = (rows[token] @ self.gate_up_proj[expert].T).chunk(2, dim=-1)
            inner = (torch.nn.functional.silu(gate) * up * weights[token, slot, None]).to(hidden.dtype)
            out.index_add_(0, token, quantized(inner, token) @ self.down_proj[expert].T)
        return out

    dense = re.compile(r"\.layers\..*\.(q_a_proj|kv_a_proj_with_mqa|q_b_proj|o_proj|(gate|up|down)_proj)$")
    for name, module in reference.named_modules():
        if name.endswith(".mlp.experts"):
            module.forward = experts.__get__(module)
        elif weight_format == "mxfp8" and not dense_bf16 and dense.search(name):
            module.register_forward_pre_hook(lambda module, args: (_as_quantized(args[0], "mxfp8"), *args[1:]))


@pytest.fixture(scope="module", params=["mxfp8", "nvfp4"])
def quantized(request):
    """A checkpoint in the format and its config, with two references on the weights it stands for: fp32, and bf16 with
    its activations quantized as the format's kernels quantize them."""
    widths = _config(n_routed_experts=16, num_experts_per_tok=8)
    config = GlmLoopModelConfig.reduced_quantized(request.param, **{
        field.name: getattr(widths, field.name) for field in dataclasses.fields(GlmLoopModelConfig)
        if field.init and field.name != "quantization_config"})
    model = reference_model(widths, for_bf16=True).to(DEVICE)
    tensors = {name: tensor.cpu() for source in (checkpoint_tensors(model), mtp_tensors(model, widths))
               for name, tensor in source}
    held, plain = quantized_checkpoint(tensors, config)
    model = load_reference(model, {
        name: tensor for name, tensor in plain.items() if f".layers.{config.num_hidden_layers}." not in name})
    rough = reference_in(model, torch.bfloat16)
    _quantize_activations(rough, request.param)
    return request.param, config, held, model, rough


def _serving(config: GlmLoopModelConfig, held: dict, k: int = 0, **changes) -> tuple[GlmLoopModelConfig, list]:
    """``config`` drafting ``k`` tokens, and the tensors its node reads."""
    config = dataclasses.replace(config, mtp_num_draft_tokens=k, **changes)
    return config, [(n, t) for n, t in held.items() if k or f".layers.{config.num_hidden_layers}." not in n]


@pytest.mark.parametrize("case", ["decode across the window", "chunked prefill past the picks"])
def test_a_quantized_checkpoint_matches_the_reference_on_its_weights(quantized, case):
    """Ours sits as near the fp32 reference as the one that rounds and quantizes as the kernels do. A checkpoint misread
    in its experts alone sits further off."""
    weight_format, config, held, fp32, rough = quantized
    n, prompt, chunk = CASES[case]
    ids = _ids(n, seed=n)
    want, near = reference_logits(fp32, ids), reference_logits(rough, ids)
    ours = _run(_engine(*_serving(config, held)), ids, prompt, chunk)
    assert _against(f"{weight_format}, {case}", ours, want, near) < BAR

    def swapped(name: str) -> str:
        return name.replace("gate_proj", "UP").replace("up_proj", "gate_proj").replace("UP", "up_proj")

    wrong = {name: held[swapped(name)] if ".experts." in name else tensor for name, tensor in held.items()}
    misread = _run(_engine(*_serving(config, wrong)), ids, prompt, chunk)
    assert _against(f"CONTROL {weight_format}, gate and up swapped, {case}", misread, want, near) > 2 * BAR


# the margin and share of near ties: a rounding that flips an activation's 3-bit or 1-bit mantissa moves it by far more
QUANTIZED_TIES = 1.0, 0.3


@pytest.mark.parametrize("k", [0, 3])
def test_a_quantized_model_replays_as_it_runs_eager(quantized, k):
    """Prefill and decode captured, with drafting and without: the same replies as the eager node's, on one request that
    decodes past the window and one past the picks. The prompts fill the captured length and each decode batch has its
    capture, since a padded batch rounds otherwise. In the NVFP4 checkpoint the MTP layer's bf16 experts are captured
    beside the trunk's."""
    weight_format, config, held, _, _ = quantized
    prompts = {1: _ids(110, seed=31), 2: _ids(2304 - 110, seed=32)}
    config, tensors = _serving(config, held, k, graph_compile=False, prefill_capture_batch_sizes=[2])
    replies = {}
    for name, capture in (("eager", None), ("captured", ([1, 2], [2304]))):
        engine = _engine(config, tensors, capture=capture, sampler="own")
        replies[name] = engine.generate(prompts, REPLY)
        assert [replay is None for replay in engine.replays] == [capture is None] * len(engine.replays)
    assert replies["captured"] == replies["eager"]
    assert all(len(set(reply)) > 2 for reply in replies["eager"].values()), "a degenerate reply"
    if k:
        _assert_plain_picks(f"{weight_format} MTP, k {k}", _engine(*_serving(config, held)), prompts, replies["eager"],
                            *QUANTIZED_TIES)


def test_a_quantized_model_compiles_and_captures(quantized):
    """The serving configuration: the captured forward compiled, MTP on, against the eager one's picks."""
    weight_format, config, held, _, _ = quantized
    prompts = {1: _ids(110, seed=31), 2: _ids(400, seed=32)}
    config, tensors = _serving(config, held, 1, prefill_capture_batch_sizes=[2])
    engine = _engine(config, tensors, capture=([2], [512]), sampler="own")
    replies = engine.generate(prompts, REPLY)
    assert None not in engine.replays
    _assert_plain_picks(f"{weight_format} MTP compiled", _engine(*_serving(config, held)), prompts, replies,
                        *QUANTIZED_TIES)


# -- as served on Blackwell ------------------------------------------------------------------------

class _Launches:
    """Every launch of the kernels a Blackwell node's few-row steps run on: how many of each, and the weights
    FlashInfer's low-row GEMMs took. A launch that a CUDA graph records counts under ``captured``, apart from the
    ``eager`` ones, and a replay launches none."""

    def __init__(self, monkeypatch):
        self.eager, self.captured = Counter(), Counter()
        for name in PREP:
            monkeypatch.setattr(mla_prep, name, _Kernel(getattr(mla_prep, name), name, self))
        gemm = flashinfer.gemm.mm_bf16

        def mm_bf16(x, weight_t, **kwargs):
            self.note(weight_t.data_ptr())
            return gemm(x, weight_t, **kwargs)

        monkeypatch.setattr(flashinfer.gemm, "mm_bf16", mm_bf16)

    def note(self, what: str | int) -> None:
        (self.captured if torch.cuda.is_current_stream_capturing() else self.eager)[what] += 1

    def clear(self) -> None:
        self.eager.clear()
        self.captured.clear()


class _Kernel:
    """A Triton kernel that notes each launch."""

    def __init__(self, kernel, name: str, launches: _Launches):
        self.kernel, self.name, self.launches = kernel, name, launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.note(self.name)
            return self.kernel[grid](*args, **kwargs)
        return launch


# the fused latent prep's two launches a pass
PREP = ("_q_norm_kernel", "_kv_write_q_rope_kernel")


@pytest.fixture
def launches(monkeypatch) -> _Launches:
    return _Launches(monkeypatch)


@pytest.fixture(scope="module", params=["bf16", "fp8", "mxfp8", "nvfp4"])
def served(request, tmp_path_factory):
    """A checkpoint on disk in each format GLM-5.4 ships in, whose query latent is as wide as the fused prep's norms
    take, and two references on the weights it stands for: fp32, and bf16 with its experts' activations quantized as
    their kernels quantize them. The bf16 checkpoint quantizes nothing, so its scale shows the smallest errors."""
    if current_platform.cuda_capability(DEVICE) not in ((10, 0), (10, 3)):
        pytest.skip("the low-row GEMMs and the bf16 dense linears are for SM100 and SM103")
    weight_format = request.param
    widths = _config(q_lora_rank=256, n_routed_experts=16, num_experts_per_tok=8)
    fields = {field.name: getattr(widths, field.name) for field in dataclasses.fields(GlmLoopModelConfig)
              if field.init and field.name != "quantization_config"}
    config = {"bf16": GlmLoopModelConfig.reduced, "fp8": partial(GlmLoopModelConfig.reduced_fp8, (128, 128))}.get(
        weight_format, partial(GlmLoopModelConfig.reduced_quantized, weight_format))(**fields)
    model = reference_model(widths, for_bf16=True).to(DEVICE)
    tensors = {name: tensor.cpu() for source in (checkpoint_tensors(model), mtp_tensors(model, widths))
               for name, tensor in source}
    held, plain = quantized_checkpoint(tensors, config)
    home = tmp_path_factory.mktemp(weight_format)
    save_file({name: tensor.clone().contiguous() for name, tensor in held.items()}, home / "model.safetensors")
    (home / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": dict.fromkeys(held, "model.safetensors")}))
    model = load_reference(model, {
        name: tensor for name, tensor in plain.items() if f".layers.{config.num_hidden_layers}." not in name})
    rough = reference_in(model, torch.bfloat16)
    if weight_format != "bf16":
        _quantize_activations(rough, weight_format, dense_bf16=True)
    return weight_format, config, home, model, rough


def _as_served(served, launches: _Launches, k: int = 0, *, changes: dict | None = None, **kwargs) -> LoopEngine:
    """An engine around the text model `GlmLoopModel` loads off ``served``'s checkpoint, with every choice of kernels
    its own, and those the ones a Blackwell node serves with. ``launches`` holds what its captures ran alone."""
    weight_format, config, home, _, _ = served
    model = GlmLoopModel(str(home), config_variant="reduced", tokenizer_mode="byte")
    model.config = dataclasses.replace(config, mtp_num_draft_tokens=k, **(changes or {}))
    lm = model.get_submodule("LLM", device=DEVICE).model
    assert model.config.dense_bf16 and not model.config.dense_fp8
    assert {type(module).__name__ for module in lm.modules()}.isdisjoint({"Fp8Linear", "Mxfp8Linear"})
    projections = lm.decode_projections()
    assert len(projections) == 3 * (model.config.num_hidden_layers + (k > 0))
    assert all(each.takes_low_rows and each.weight.dtype == torch.bfloat16 for each in projections)
    experts = {"bf16": "down_proj", "fp8": "down_proj_fp8"}.get(weight_format, "down_proj_packed")
    assert getattr(lm.model.layers[-1].mlp.experts, experts).dtype == (
        torch.bfloat16 if weight_format == "bf16" else torch.uint8)
    launches.clear()
    engine = LoopEngine(model.config, None, lm=lm, device=DEVICE, page_size=128, max_num_pages=128, **kwargs)
    # finalizing a loaded model again leaves it as it was
    assert lm.decode_projections() == projections
    return engine


def _attention_weights(engine: LoopEngine) -> set[int]:
    """Where the weights of the two few-row projections of every attention layer are, the MTP layer's too."""
    lm = engine.lm
    layers = [*lm.model.layers, *(() if lm.mtp is None else (lm.mtp.transformer_layer,))]
    return {each.weight.data_ptr() for layer in layers
            for each in (layer.self_attn.fused_qkv_a_proj, layer.self_attn.q_b_proj)}


def _references(served, ids: torch.Tensor, prompt: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Both references' logits after ``ids``, of which steps past `_DECODE_MAX_TOKENS` rows ran the first ``prompt``."""
    weight_format, _, _, fp32, rough = served
    assert prompt > _DECODE_MAX_TOKENS
    if weight_format == "fp8":
        rough.prompt_rows = prompt
    return reference_logits(fp32, ids), reference_logits(rough, ids)


@pytest.mark.parametrize("case", ["decode across the window", "chunked prefill past the picks"])
def test_the_served_kernels_match_the_reference(served, launches, monkeypatch, case):
    """The model as production builds it, on kernels the 128-wide query latent of the tests above keeps off: the fused
    latent prep on every pass of every layer, FlashInfer's low-row GEMMs on the attention's projections at one row and
    none past 32, and an fp8 checkpoint's dense linears from bf16. A prep that hands each head another's rotated
    queries sits further off."""
    weight_format, config, *_ = served
    n, prompt, chunk = CASES[case]
    ids = _ids(n, seed=n)
    engine = _as_served(served, launches)
    engine.prefill({1: ids[:prompt]}, chunk=chunk)
    passes, prompts, steps = sum(1 for _ in config.schedule), -(-prompt // (chunk or prompt)), n - prompt
    assert launches.eager == dict.fromkeys(PREP, passes * prompts), "an unfused prep, or a few-row GEMM of a prompt"
    launches.clear()
    engine.feed({1: ids[prompt:]})
    assert all(launches.eager[name] == passes * steps for name in PREP)
    assert sum(launches.eager[weight] for weight in _attention_weights(engine)) == 2 * passes * steps
    want, near = _references(served, ids, prompt)
    assert _against(f"{weight_format} as served, {case}", engine.logits(1), want, near) < BAR

    write = mla_prep.kv_write_q_rope
    monkeypatch.setattr(mla_prep, "kv_write_q_rope", lambda *args: write(*args).flip(1))
    wrong = _run(_as_served(served, launches), ids, prompt, chunk)
    assert _against(f"CONTROL {weight_format} as served, heads swapped, {case}", wrong, want, near) > 2 * BAR


def _assert_reference_picks(name: str, served, prompts: dict, replies: dict) -> None:
    """Each token of ``replies`` is the fp32 reference's pick after the same tokens, or a near tie by the scale of the
    other reference, which rounds as the kernels do: with every logit as near fp32's as that one's furthest here, a
    pick is off by at most twice that. At most 1 in 10 are, and 3 in 10 under MXFP8 and NVFP4, whose activations round
    the most. The same tokens a place late are refused."""
    share = 0.3 if served[0] in ("mxfp8", "nvfp4") else 0.1

    def fits(off: torch.Tensor, margin: float) -> bool:
        return bool(off.max() < margin and (off > 0).float().mean() < share)

    for rid, ids in prompts.items():
        reply = torch.tensor(replies[rid])
        want, near = (each.cpu()[len(ids) - 1:].float() for each in _references(
            served, torch.cat([ids, reply[:-1]]), len(ids)))
        margin = 2 * float((near - want).abs().max())
        off, late = (want.max(-1).values - want.gather(1, tokens[:, None])[:, 0] for tokens in (reply, reply.roll(1)))
        print(f"PARITY | {name}, request {rid} | {len(reply)} tokens, {int((off > 0).sum())} off the fp32 reference's "
              f"pick, by at most {float(off.max()):.3f} of {margin:.3f} allowed | CONTROL a place late, "
              f"{int((late > 0).sum())} off, by at most {float(late.max()):.3f}")
        assert fits(off, margin) and not fits(late, margin)


@pytest.mark.parametrize("compiled", [False, True])
def test_captured_mtp_as_served_matches_the_reference(served, launches, compiled):
    """MTP as served, three drafts a step and each step planned while the last one runs. Every graph records the served
    kernels, the MTP layer's among them, and every step replays one. Each step's first draft is plain decode's token
    and the MTP layer makes the other two, so blocks are kept in part, and the reply is still the reference's."""
    prompts, k = {1: _ids(110, seed=31), 2: _ids(2030, seed=32)}, 3
    first = _as_served(served, launches, sampler="own").generate(prompts, REPLY)
    assert all(len(set(reply)) > 2 for reply in first.values()), "a degenerate reply"
    _assert_reference_picks(f"{served[0]} as served, plain", served, prompts, first)
    engine = _as_served(served, launches, k, capture=([2], [2304]), sampler="own", changes=dict(
        graph_compile=compiled, prefill_capture_batch_sizes=[2]))
    assert all(launches.captured[name] for name in PREP)
    assert launches.captured.keys() >= _attention_weights(engine), "a graph holds an attention's plain GEMM"
    launches.clear()
    replies = engine.generate(prompts, REPLY, first_drafts=first, ahead=True)
    assert None not in engine.replays and not launches.eager and not launches.captured, "a step ran outside its graph"
    kept, name = engine.node.sampler.spec.accepted_hist.tolist(), f"{served[0]} as served, MTP {k}, compiled {compiled}"
    print(f"PARITY | {name} | verify rows by drafts kept {kept}")
    assert sum(kept[1:k]) > 0, "no block was kept in part"
    _assert_reference_picks(name, served, prompts, replies)
