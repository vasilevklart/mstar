"""A BAGEL request with neither text nor an image is refused in ``process_prompt``,
a 400 before admission, as Orpheus's is. Without either, the prefill schedule is
empty and the request would open on a decode with no token; blank text would
generate from the template alone.
"""

from __future__ import annotations

import re

import pytest
import torch
from test_model_kv_layouts import _bagel, _pointer

from mstar.conductor.request_info import DEFAULT_PARTITION
from mstar.model.bagel.submodules import DENOISE_WALKS
from mstar.model.base import DECODE


def _model():
    model = _bagel()
    model.config.num_timesteps, model.config.timestep_shift = 3, 3.0  # a generation's guidance window
    return model


NO_TEXT = {"none": (None, []), "empty": ("", ["text"]), "blank": (" \n\t", ["text"])}


@pytest.mark.parametrize("output", ["text", "image"])
@pytest.mark.parametrize(("prompt", "inputs"), NO_TEXT.values(), ids=NO_TEXT.keys())
def test_no_text_and_no_image_is_refused(prompt, inputs, output):
    with pytest.raises(ValueError, match="BAGEL requires a text prompt or an image"):
        _model().process_prompt(prompt, inputs, [output], tensors={})


@pytest.mark.parametrize("think", [False, True])
@pytest.mark.parametrize(("outputs", "asked"), [
    (["audio"], "audio"),  # the SDK's tts: walk_plan crashed on it, a 500
    (["video"], "video"),
    (["text", "audio"], "text, audio"),
    (["text", "image"], "text, image"),  # walk_plan would make the text alone
    ([], "none"),
])
def test_an_output_bagel_does_not_make_is_refused_naming_it(outputs, asked, think):
    message = ("BAGEL makes one output per request, text or an image (with think_mode, an image and its reasoning "
               f"text: image, text); this request asked for {asked}")
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _model().process_prompt("say hi", ["text"], outputs, tensors={}, think_mode=think)


def _walks(model, outputs, **kwargs):
    out = model.process_prompt("draw a cat", ["text"], outputs, tensors={}, **kwargs)
    signals = {name: [_pointer(t) for t in tensors] for name, tensors in out.new_input_tensors.items()}
    # The data worker consumes the state layout and passes the other metadata to the planner.
    kwargs.update({k: v for k, v in out.metadata.items() if k not in ("state_layout", "keyed_spans")})
    return [step.walk for step in model.walk_plan(DEFAULT_PARTITION, ["text"], outputs, signals, kwargs)]


def test_repeated_text_selects_one_text_plan():
    model = _model()
    assert _walks(model, ["text", "text"]) == _walks(model, ["text"]) == ["prefill_text", DECODE]
    with pytest.raises(ValueError, match=r"this request asked for text, text, image$"):
        _walks(model, ["text", "text", "image"])


@pytest.mark.parametrize("inherited", [False, True], ids=["request", "deployment"])
def test_think_mode_makes_an_image_and_its_reasoning_text(inherited):
    model = _model()
    model.config.think_mode = inherited
    kwargs = {} if inherited else {"think_mode": True}
    walks = _walks(model, ["image", "text"], **kwargs)
    assert _walks(model, ["image", "text", "image"], **kwargs) == walks
    assert walks[walks.index(DECODE) + 1] in DENOISE_WALKS
    with pytest.raises(ValueError, match=r"this request asked for image, text$"):
        _walks(model, ["image", "text"], think_mode=False)


@pytest.mark.parametrize("output", ["text", "image"])
def test_an_image_alone_is_still_prefilled(output):
    """Understanding or editing an image with no text: the image is the prefill."""
    out = _model().process_prompt("", ["image"], [output], tensors={"image_inputs": [torch.rand(3, 64, 64)]})

    assert out.metadata["state_layout"]["kv"]["main"].spans


@pytest.mark.parametrize("output", ["text", "image"])
@pytest.mark.parametrize("inputs", [["image"], ["image", "text"]])
def test_a_declared_image_that_never_came_is_refused(inputs, output):
    with pytest.raises(ValueError, match="multimodal input mismatch"):
        _model().process_prompt(None, inputs, [output], tensors={"image_inputs": []})
