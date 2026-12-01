"""`BlockWindow`: a window in which each block a step names on a row (`ArrayStep.blocks`) sees itself whole, as Gemma
4's sliding layers read an image's tokens. Its spec is its `Window`'s, so a model reading the window on its text walks
and the blocks on its image walk runs both on one resource; the step's blocks reach that resource's step on the image
walk only; a step's blocks are checked against its rows; and only a resource that runs them (FlashInfer's paged
attention, whose block pass `test_gemma4_gpu.py` checks against transformers' mask) may hold the read."""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources import AttentionStep, Segment, StepContext, SubmoduleStep
from mstar.engine.resources.attn.config import AttentionSpec
from mstar.engine.state import Array, ArrayStep, Attend, BlockWindow, KVEntry, Read, Window
from mstar.engine.state.adapters import build_specs, node_handles, state_steps

WINDOW = 4
TEXT, IMAGE = frozenset({"prefill_text", "decode"}), frozenset({"prefill_vision"})
SEGMENTS = [Segment(1, "main", 12), Segment(2, "main", 5)]


def _kv(image=Read(mask=BlockWindow(WINDOW), op=Attend(q_heads=4), walks=IMAGE)) -> Array:
    return Array("kv", nodes={"LLM"}, layers={0, 1}, entry=KVEntry(heads=2, head_dim=8), max_len=64, reads={
        "local": Read(mask=Window(WINDOW), op=Attend(q_heads=4), walks=TEXT), "local_image": image,
    })


class _Model:
    def __init__(self, *declarations):
        self.declarations = list(declarations)

    def declare_state(self):
        return self.declarations

    def get_combined_graph_walks(self):
        return {"LLM": {"mixed": {"prefill_text", "decode"}}}


class _KV:
    def layer_view(self, i):
        return torch.zeros(1)


def _handles(array: Array, attention=None) -> dict:
    attention = SimpleNamespace(reads_blocks=True) if attention is None else attention
    return node_handles(_Model(array), "LLM", {"kv": _KV(), "local": attention})


def _opened(handle, declared: ArrayStep, walk: str) -> None:
    step = SubmoduleStep(segments=SEGMENTS, state={"kv": declared})
    step.set_ctx(StepContext((1, 2), walk, 0, False))
    handle.begin_step(step)


def test_the_window_and_its_blocks_build_one_spec():
    (spec,) = [spec for spec in build_specs([_kv()]) if isinstance(spec, AttentionSpec)]
    assert (spec.resource_key, spec.config.sliding_window, spec.config.layers) == ("local", WINDOW, (0, 1))


def test_a_steps_blocks_reach_the_attention_step_on_the_image_walk_only():
    handles = _handles(_kv())
    blocks = {(1, "main"): ((2, 6), (8, 11))}
    declared = {"kv": ArrayStep(blocks=blocks)}
    image = state_steps(SubmoduleStep(segments=SEGMENTS, state=declared), handles, graph_walk="prefill_vision")
    assert image.steps["local"] == AttentionStep(segments=SEGMENTS, causal=True, blocks=blocks)
    text = state_steps(SubmoduleStep(segments=SEGMENTS, state={"kv": ArrayStep()}), handles, graph_walk="decode")
    assert text.steps["local"] == AttentionStep(segments=SEGMENTS, causal=True)


@pytest.mark.parametrize("walk, blocks, refusal", [
    ("decode", {(1, "main"): ((2, 6),)}, "no read of the array is a BlockWindow"),
    ("prefill_vision", {(3, "main"): ((2, 6),)}, "has no segment in the step"),
    ("prefill_vision", {(1, "main"): ((2, 13),)}, "within its span of 12"),
    ("prefill_vision", {(1, "main"): ((6, 8), (2, 4))}, "aren't in order"),
    ("prefill_vision", {(1, "main"): ((2, 6), (5, 8))}, "apart"),
    ("prefill_vision", {(2, "main"): ((3, 3),)}, "within its span"),
])
def test_blocks_a_step_cant_mean_are_refused(walk, blocks, refusal):
    (handle,) = (h for name, h in _handles(_kv()).items() if name == "kv")
    with pytest.raises(ValueError, match=refusal):
        _opened(handle, ArrayStep(blocks=blocks), walk)


def test_a_resource_that_doesnt_run_blocks_is_refused_the_read():
    with pytest.raises(ValueError, match="only FlashInfer's paged attention reads"):
        _handles(_kv(), attention=SimpleNamespace())
