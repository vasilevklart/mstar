"""The GLM-5.4 serving configs against docs/mintlify/models/glm-5-4.mdx: its deploy picker names every one, and each
config, plain and with the page's overrides, starts and holds its requests."""
import json
import logging
import re
from pathlib import Path

import pytest
import yaml
from test_glm_configs import DEPLOY, _merged, _model

from mstar.engine.accelerator_graph_config import DEFAULT_CAPTURE_BATCH_SIZES
from mstar.model.glm_loop.config import INDEX_KEYS, KV, KV_LOOP_SWA
from mstar.model.glm_loop.submodules import CHUNK
from mstar.model.utils import check_kv_pools_fit
from mstar.validation import validate_deployment
from mstar.worker.engine_manager import _split_token_ladders

ROOT = Path(__file__).resolve().parents[2]
DOCS = (ROOT / "docs" / "mintlify" / "models" / "glm-5-4.mdx").read_text()
((CHECKPOINT,),) = (json.loads(found) for found in DEPLOY.findall(DOCS))
PICKER = {config["file"]: config for config in CHECKPOINT["configs"]}
MTP, VISION, NVFP4 = "MTP drafting", "images and video", "NVFP4 on four GPUs"
STEPS, FP8 = "prompt steps of 8,192 tokens, with MTP", "FP8 latents"
# what each YAML block of the page is for, its first line, and the block
OVERRIDES = {what: yaml.safe_load(body) for body, what in re.findall(
    r"^```yaml\n(# glm_loop: (.+?)\n.*?)^```$", DOCS, re.M | re.S)}
DEPLOYMENTS = [pytest.param(name, overrides, id="-".join((name, *overrides))) for name, overrides in (
    *((name, overrides) for name in PICKER for overrides in (
        (), (MTP,), (VISION,), (MTP, VISION), (MTP, STEPS))),
    ("glm_loop_tp4.yaml", (NVFP4,)), ("glm_loop_tp4.yaml", (NVFP4, MTP, VISION)), ("glm_loop_tp4.yaml", (FP8, MTP)),
)]


def _config(name: str, overrides: tuple[str, ...] = ()) -> dict:
    """``configs/<name>``, with the page's overrides laid on this config's own ranks."""
    cfg = out = yaml.safe_load((ROOT / "configs" / name).read_text())
    for what in overrides:
        out = _merged(out, OVERRIDES[what])
    if VISION in overrides:
        (llm,) = [group for group in out["node_groups"] if group["node_names"] == ["LLM"]]
        llm.update({key: cfg["node_groups"][0][key] for key in ("ranks", "tp_size")})
    return out


def test_the_picker_lists_every_config():
    assert set(PICKER) == {path.name for path in (ROOT / "configs").glob("glm_loop*.yaml")}
    assert CHECKPOINT["key"] == "glm_loop"
    assert set(OVERRIDES) == {MTP, VISION, NVFP4, STEPS, FP8}


@pytest.mark.parametrize("name", sorted(PICKER))
def test_config_matches_its_entry(name):
    entry, cfg = PICKER[name], _config(name)
    (group,) = cfg["node_groups"]
    assert cfg["model"] == "glm_loop" and entry["layout"] == f"TP{entry['gpus']}"
    assert group["ranks"] == list(range(entry["gpus"])) and group["tp_size"] == entry["gpus"]
    # the serving window is named twice, for the conductor and for the model
    assert cfg["model_kwargs"]["max_seq_len"] == cfg["max_seq_len"] == _model(cfg).config.max_seq_len


@pytest.mark.parametrize("name, overrides", DEPLOYMENTS)
def test_deployment_starts(name, overrides, tmp_path):
    cfg = _config(name, overrides)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg))
    model = _model(cfg)
    validate_deployment(model, cfg, str(path))
    assert (model.vision_config is not None) == (VISION in overrides)
    assert (model.config.mtp_num_draft_tokens > 0) == (MTP in overrides)


def test_the_larger_prompt_steps_have_captures_of_whole_prompts_and_of_parts():
    cfg = _config("glm_loop_tp8.yaml", (MTP, STEPS))
    budget = cfg["max_batch_tokens"]["LLM"]["prefill"]
    ladders, regions = _split_token_ladders(cfg["prefill_token_buckets"], _model(cfg))
    assert not regions and {walk: max(ladder) for walk, ladder in ladders["LLM"].items()} == {
        "prefill": budget, CHUNK: budget}


def test_nvfp4_on_four_gpus_has_the_eight_gpu_pools():
    four, eight = _config("glm_loop_tp4.yaml", (NVFP4,)), _config("glm_loop_tp8.yaml")
    assert four["resources"] == eight["resources"] != _config("glm_loop_tp4.yaml")["resources"]
    assert _model(four).model_path_hf == "RadixArk/GLM-5.4-NVFP4"


@pytest.mark.parametrize("k", [0, 1, 3])
@pytest.mark.parametrize("name", sorted(PICKER))
def test_the_pools_hold_a_full_window_and_every_requests_loop_window(name, k, caplog):
    """Both pools hold one request at the whole window, so no request waits for good. The loop's holds the pages each
    other request keeps while it decodes as well, up to three with the drafts a step verifies, so it never holds up a
    decode."""
    cfg = _merged(_config(name), {"model_kwargs": {"mtp_num_draft_tokens": k}})
    pools = cfg["resources"]
    requests, window = cfg["max_concurrent_requests"], cfg["max_seq_len"]
    assert requests <= max(DEFAULT_CAPTURE_BATCH_SIZES)
    assert set(pools) == {KV, KV_LOOP_SWA, INDEX_KEYS}
    assert pools[KV]["page_size"] == pools[KV_LOOP_SWA]["page_size"] == _model(cfg).config.loop_swa_window == 128
    assert (pools[KV]["max_num_pages"] - 1) * 128 >= window
    assert pools[KV_LOOP_SWA]["max_num_pages"] == window // 128 + 3 * requests + 1
    caplog.set_level(logging.INFO)
    check_kv_pools_fit(_model(cfg), cfg, name, logging.getLogger(__name__))
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


@pytest.mark.parametrize("kwargs, message", [
    ({"mtp_num_draft_tokens": -1}, "mtp_num_draft_tokens"),
    ({"dsa_long_context": False}, "always serves through its DSA"),
    ({"max_seq_len": 1 << 21}, "max_seq_len"),
])
def test_a_knob_the_model_does_not_serve_is_refused_at_startup(kwargs, message):
    cfg = _merged(_config("glm_loop_tp8.yaml"), {"model_kwargs": kwargs})
    with pytest.raises(ValueError, match=message):
        _model(cfg)
