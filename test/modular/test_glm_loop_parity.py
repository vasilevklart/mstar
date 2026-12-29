"""GLM-5.4 against transformers' ``glm_loop`` on random fp32 weights: ours through the real engine and its state (KV
pools with their pages, the DSA resource, the window read), a prompt whole, in chunks and decoded a token at a time, on
both sides of the loop's window and of ``index_topk``, and with images and videos. Beside each kind of case are models
with one mechanism wrong, which the same bar has to refuse.

The reference runs each whole sequence at once, without a cache, so nothing it does depends on how ours was fed.
"""
from __future__ import annotations

import dataclasses
import sys
import types

import pytest
import torch

pytest.importorskip("transformers.models.glm_loop", reason="the reference is transformers' glm_loop (#52355)")

from transformers.models.glm_loop import modeling_glm_loop as reference_module  # noqa: E402

from mstar.engine.resources.kv import manager as kv_mod  # noqa: E402
from mstar.model.glm_loop.config import GlmLoopModelConfig, GlmLoopVisionConfig  # noqa: E402
from mstar.model.glm_loop.tests.testing import (  # noqa: E402
    Agreement,
    LoopEngine,
    checkpoint_tensors,
    compare,
    grow_media_kwargs,
    media_prompt,
    reference_logits,
    reference_model,
)

# The logits have a spread of about 1. Ours and the reference's differ by fp32 rounding, near 1e-5; the mildest wrong
# model below moves them by more than ten times the bar.
MAX_ABS, MIN_COS = 1e-4, 1 - 1e-8


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(rmsnorm=lambda x, w, eps=1e-6: (
        x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype))
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setattr(kv_mod, "KVTransferManager", _StubTransfer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _config(**overrides) -> GlmLoopModelConfig:
    """A window of 16 and 64 picks, so a short prompt crosses both."""
    return GlmLoopModelConfig.reduced(**overrides)


def _served_config(**overrides) -> GlmLoopModelConfig:
    """GLM-5.4's own window and pick count on the reduced widths."""
    return _config(loop_swa_window=128, index_topk=2048, max_seq_len=4096, **overrides)


_REFERENCES: dict = {}


def _reference(config: GlmLoopModelConfig, seed: int = 0):
    """The reference and its weights under the checkpoint's names, built once a module for each config."""
    key = (config.loop_swa_window, config.index_topk, seed)
    if key not in _REFERENCES:
        model = reference_model(config, seed)
        _REFERENCES[key] = model, list(checkpoint_tensors(model))
    return _REFERENCES[key]


def _ids(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(seed))


def _show(name: str, *results: Agreement) -> None:
    for each in results:
        print(f"PARITY | {name} | rows {each.rows} | max_abs {each.max_abs:.3e} | 1-min_cos {1 - each.min_cos:.2e} | "
              f"argmax {each.argmax:.4f}")


def _passes(name: str, *results: Agreement) -> None:
    _show(name, *results)
    assert all(each.within(MAX_ABS, MIN_COS) for each in results), results


def _fails(name: str, result: Agreement) -> None:
    """A wrong model is refused, and by a margin rounding can't close."""
    _show(f"CONTROL {name}", result)
    assert not result.within(MAX_ABS, MIN_COS) and result.max_abs > 10 * MAX_ABS, result


# -- text -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("kernels", ["auto", "reference"])
@pytest.mark.parametrize("chunk", [None, 37])
def test_prefill(kernels, chunk):
    """200 tokens past the window and the picks, whole and in chunks that cut across pages."""
    config = _config(kernels=kernels)
    reference, weights = _reference(config)
    ids = _ids(200)
    engine = LoopEngine(config, iter(weights))
    engine.prefill({1: ids}, chunk=chunk)
    _passes(f"prefill 200, window 16, topk 64, chunk {chunk}, kernels {kernels}",
            compare(engine.logits(1), reference_logits(reference, ids)))


def test_a_batch_decodes_across_the_window_and_the_picks():
    """Two requests in one batch, each fed its tail a token a step, over window pages the pool lets go of."""
    config = _config()
    reference, weights = _reference(config)
    a, b = _ids(140, seed=2), _ids(133, seed=3)
    engine = LoopEngine(config, iter(weights))
    engine.prefill({1: a[:12], 2: b[:5]})
    engine.feed({1: a[12:], 2: b[5:]})
    pool = engine.engine._resources["kv_loop_swa"]._streams
    assert all(pool[rid]["main"].released >= 100 for rid in (1, 2)), "the window's pages were never released"
    _passes("decode 12->140 and 5->133 in a batch, window 16, topk 64",
            compare(engine.logits(1), reference_logits(reference, a)),
            compare(engine.logits(2), reference_logits(reference, b)))


def test_decode_across_the_served_window():
    """GLM-5.4's window of 128 on 128-token pages: decode from inside it until whole pages have left it."""
    config = _served_config()
    reference, weights = _reference(config)
    ids = _ids(300, seed=4)
    engine = LoopEngine(config, iter(weights), page_size=128, max_num_pages=64)
    engine.prefill({1: ids[:120]})
    engine.feed({1: ids[120:]})
    assert engine.engine._resources["kv_loop_swa"]._streams[1]["main"].released == 128
    _passes("decode 120->300, window 128, topk 2048, page 128", compare(
        engine.logits(1), reference_logits(reference, ids)))


@pytest.mark.parametrize("chunk", [None, 512])
def test_decode_across_the_served_picks(chunk):
    """GLM-5.4's 2048 picks: a prompt that ends below them, whole or in chunks, decoded past them."""
    config = _served_config()
    reference, weights = _reference(config)
    ids = _ids(2064, seed=5)
    engine = LoopEngine(config, iter(weights), page_size=128, max_num_pages=64)
    engine.prefill({1: ids[:2040]}, chunk=chunk)
    engine.feed({1: ids[2040:]})
    _passes(f"decode 2040->2064, window 128, topk 2048, prefill chunk {chunk}",
            compare(engine.logits(1), reference_logits(reference, ids)))


def test_prefill_past_the_served_picks_in_chunks():
    config = _served_config()
    reference, weights = _reference(config)
    ids = _ids(2300, seed=6)
    engine = LoopEngine(config, iter(weights), page_size=128, max_num_pages=64)
    engine.prefill({1: ids}, chunk=700)
    _passes("prefill 2300, window 128, topk 2048, chunk 700", compare(
        engine.logits(1), reference_logits(reference, ids)))


def test_the_reference_agrees_with_itself_from_its_cache():
    """The scale of the bar: the reference decoding from its own cache against its whole-sequence run."""
    config = _config()
    reference, _ = _reference(config)
    ids, rows = _ids(90, seed=7), []
    reference.model.rope_deltas = None
    with torch.no_grad():
        out = reference(input_ids=ids[None, :20], use_cache=True)
        rows.append(out.logits[0])
        for t in range(20, len(ids)):
            out = reference(input_ids=ids[None, t:t + 1], cache=out.cache, use_cache=True)
            rows.append(out.logits[0])
    _passes("reference from its cache against itself", compare(torch.cat(rows), reference_logits(reference, ids)))


# -- images and videos ----------------------------------------------------------------------------

MEDIA_PROMPTS = {
    "image": [5, ("image", 8, 12), 20],
    # wider than tall, then a video whose frame groups each open a grid of their own
    "image and video": [4, ("image", 4, 16), 3, ("video", 3, 8, 4), 30],
}


@pytest.mark.parametrize("chunk", [None, 23])
@pytest.mark.parametrize("prompt", MEDIA_PROMPTS)
def test_media_prompt_then_decode(prompt, chunk):
    """3D mRoPE over the media runs, chunks that cut inside a run, and decode from the position the prompt ended at."""
    config = _config()
    vision = GlmLoopVisionConfig.reduced(config.hidden_size)
    reference, weights = _reference(config)
    ids, media, kwargs = media_prompt(config, vision, reference, MEDIA_PROMPTS[prompt])
    tail = _ids(40, seed=8)
    engine = LoopEngine(config, iter(weights), vision=True)
    engine.prefill({1: ids}, chunk=chunk, media={1: media})
    engine.feed({1: tail})
    want = reference_logits(reference, torch.cat([ids, tail]), **grow_media_kwargs(kwargs, len(tail)))
    _passes(f"{prompt}, {len(ids)} tokens then 40 decoded, chunk {chunk}", compare(engine.logits(1), want))


# -- what the bar refuses -------------------------------------------------------------------------

def _own_picks(attention) -> None:
    """The second pass of a layer with an indexer picks again, from its own hidden states."""
    select = attention._select

    def picking(hidden_states, q_c, ropes, cycle=0):
        picks = select(hidden_states, q_c, ropes, cycle)
        if cycle and attention.indexer is not None:
            q, weights = attention.indexer.compute_query(q_c, hidden_states, ropes)
            picks = attention.index.read(attention.layer, q, weights=weights)
        return picks

    attention._select = picking


def _text_engine(config: GlmLoopModelConfig, weights, ids: torch.Tensor, prompt: int) -> LoopEngine:
    engine = LoopEngine(config, iter(weights))
    engine.prefill({1: ids[:prompt]})
    engine.feed({1: ids[prompt:]})
    return engine


@pytest.mark.parametrize("window", [15, 17])
def test_a_window_off_by_one_is_refused(window):
    config = _config()
    reference, weights = _reference(config)
    ids = _ids(100, seed=9)
    engine = _text_engine(dataclasses.replace(config, loop_swa_window=window), weights, ids, 80)
    _fails(f"window {window} for 16", compare(engine.logits(1), reference_logits(reference, ids)))


@pytest.mark.parametrize("window", [127, 129])
def test_the_served_window_off_by_one_is_refused(window):
    config = _served_config()
    reference, weights = _reference(config)
    ids = _ids(140, seed=9)
    engine = _text_engine(dataclasses.replace(config, loop_swa_window=window), weights, ids, 120)
    _fails(f"window {window} for 128", compare(engine.logits(1), reference_logits(reference, ids)))


def test_a_loop_without_its_damp_gates_is_refused():
    config = _config()
    reference, weights = _reference(config)
    ids = _ids(100, seed=9)
    engine = LoopEngine(config, iter(weights))
    engine.lm.model.damp = lambda cycle, hidden: hidden.new_ones(hidden.shape[0], 1)
    engine.prefill({1: ids})
    _fails("damp gates off", compare(engine.logits(1), reference_logits(reference, ids)))


@pytest.mark.parametrize("served", [False, True])
def test_a_second_pass_that_picks_for_itself_is_refused(served):
    config = _served_config() if served else _config()
    reference, weights = _reference(config)
    ids = _ids(2300 if served else 100, seed=6)
    engine = LoopEngine(config, iter(weights), page_size=128, max_num_pages=64)
    for layer in engine.lm.model.layers:
        _own_picks(layer.self_attn)
    engine.prefill({1: ids})
    _fails(f"second pass runs its indexer, topk {config.index_topk}",
           compare(engine.logits(1), reference_logits(reference, ids)))


def test_an_overlap_counted_once_is_refused(monkeypatch):
    """A position in both banks attends twice. The reference with its first bank closed wherever its window is open is
    another model than ours."""
    config = _config()
    reference, weights = _reference(config)
    ids = _ids(100, seed=9)
    engine = _text_engine(config, weights, ids, 80)
    forward = reference_module.GlmLoopAttention.forward

    def once(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        if kwargs.get("loop_prefix_key_values") is not None:
            closed = torch.finfo(attention_mask.dtype).min
            attention_mask = attention_mask.masked_fill(kwargs["loop_window_mask"] == 0, closed)
        return forward(self, hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
                       **kwargs)

    _passes("the overlap counted twice", compare(engine.logits(1), reference_logits(reference, ids)))
    monkeypatch.setattr(reference_module.GlmLoopAttention, "forward", once)
    _fails("the overlap counted once", compare(engine.logits(1), reference_logits(reference, ids)))


def test_qwens_mrope_axes_are_refused():
    """The axes differ only where a prompt's grids do, so the prompt holds an image."""
    config = _config()
    vision = GlmLoopVisionConfig.reduced(config.hidden_size)
    reference, weights = _reference(config)
    ids, media, kwargs = media_prompt(config, vision, reference, MEDIA_PROMPTS["image"])
    engine = LoopEngine(config, iter(weights), vision=True)
    # `recompose_frequencies` over sections (2, 3, 3): T takes the tail
    engine.lm.model.rotary_emb.axes = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    engine.prefill({1: ids}, media={1: media})
    _fails("Qwen's mRoPE axes", compare(engine.logits(1), reference_logits(reference, ids, **kwargs)))


# -- the cases tell the mechanisms apart ----------------------------------------------------------

def test_the_random_model_exercises_every_mechanism():
    """The gates blend rather than pass or block, each indexer picks its own positions, and a pick isn't just the
    newest entries, so a wrong gate or a wrong pick shows in the logits."""
    config = _config()
    reference, weights = _reference(config)
    ids, betas, picks = _ids(200), [], {}
    engine = LoopEngine(config, iter(weights))
    stack = engine.lm.model
    damp = stack.damp
    stack.damp = lambda cycle, hidden: betas.append(damp(cycle, hidden)) or betas[-1]
    for layer in stack.layers:
        attention = layer.self_attn
        if attention.indexer is not None:
            index_pass = attention._index_pass

            def recording(*args, i=attention.layer_idx, index_pass=index_pass):
                out = index_pass(*args)
                picks.setdefault(i, out)
                return out

            attention._index_pass = recording
    engine.prefill({1: ids})
    for beta in betas:
        middle = ((beta > 0.1) & (beta < 0.9)).float().mean()
        assert len(betas) == 2 and middle > 0.7 and beta.std() > 0.1, (float(middle), float(beta.std()))
    assert sorted(picks) == [0, 1, 5]
    last = {i: set(rows[-1].tolist()) for i, rows in picks.items()}
    for i, j in ((0, 1), (0, 5), (1, 5)):
        assert len(last[i] & last[j]) < 0.7 * config.index_topk, (i, j)
    # one request on fresh pages: its slots run in position order from its first page
    newest = set(sorted(set().union(*last.values()))[-config.index_topk:])
    assert all(len(rows & newest) < 0.7 * config.index_topk for rows in last.values())
