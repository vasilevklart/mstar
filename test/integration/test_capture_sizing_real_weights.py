"""Shipped configs boot from real weights under ``MSTAR_CHECK_CAPTURE_SIZING=1`` (GPU).

Capture sizing runs one eager forward a slot, slot 0 last, and sizes a bucket at
slot 0's: the first, on another slot, compiles and autotunes, so slot 0's is a
warm one (`mstar.engine.accelerator_graph_runner._warm_up`). That rests on slot 0's
later forwards peaking no higher. The check runs them and fails startup where one
peaks above the size by more than the allocator's unsplit blocks explain
(`mstar.engine.accelerator_graph_runner._UNSPLIT_SLACK`, 2 MiB). Each config here
boots under it, with every bucket's capture required, and every rank must log a
check of every bucket it names: Qwen3-8B's mixed step of 128 rows and 4096 tokens peaked
64 MiB higher after its compiling forward than in it, so sized at that forward it
fails here.

A lean twin runs its full bucket's kernels, so it must also size within a few MiB
of its checked forward, and stay in the plan. The stream's cuBLAS workspace, which each throwaway capture
frees and the next forward makes again, put Qwen3-8B's lean decode buckets 32 MiB
above it, past their walk's lender, when a bucket's first forward counted in its size.

GLM-5.3-Flash runs its TP8 config at TP4 where only four GPUs are free; the buckets
are the config's either way. Skips unless the checkpoint is fully cached and the
ranks have GPUs.

    pytest test/integration/test_capture_sizing_real_weights.py -q -s
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
E2E = REPO / "test" / "e2e"

LEAN = "LLM decode[bs=1,tokens=1,lean=sampler] slot=0"
# config, checkpoint, the fewest GPUs to run it on, buckets whose check every rank must log
CASES = [
    ("qwen3_8b.yaml", "Qwen/Qwen3-8B", 1, ["LLM mixed[bs=128,tokens=4096] slot=0", LEAN]),
    ("qwen3_5_9b.yaml", "Qwen/Qwen3.5-9B", 1, [LEAN]),
    ("glm5_next_tp8.yaml", "zai-org/GLM-5.3-Flash", 4, ["LLM prefill[bs=4,tokens=4096] slot=0", LEAN]),
]
CHECKED = re.compile(r"\[(worker_\d+)\] .*?: (.*): the warm-up forwards sizing skips peaked at ([\d.]+) MiB, against "
                     r"the ([\d.]+) MiB it sized the bucket at \(MSTAR_CHECK_CAPTURE_SIZING\)")
# a plan line; MSTAR_REQUIRE_ACCELERATOR_GRAPHS leaves lean twins out of what it requires
LEAN_PLANNED = re.compile(r"\[(worker_\d+)\] .*CapturePlan\[.*?\] (.*): .*\((\d+) of (\d+) lean twins\)")
# how far above its warm forward a lean twin may be sized: 0.01 MiB on H200, where the
# cuBLAS workspace is 32 MiB
LEAN_SLACK_MIB = 4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _server_module():
    key = "_e2e_server"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, E2E / "server.py")
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


def _cached(repo: str) -> bool:
    """Whether a snapshot of ``repo`` holds every shard its index names (or its one shard)."""
    from huggingface_hub import snapshot_download

    try:
        snap = Path(snapshot_download(repo, local_files_only=True))
    except Exception:
        return False
    index = snap / "model.safetensors.index.json"
    if index.is_file():
        return all((snap / shard).is_file() for shard in set(json.loads(index.read_text())["weight_map"].values()))
    return (snap / "model.safetensors").is_file()


@pytest.mark.parametrize(("config", "repo", "fewest", "pinned"), CASES, ids=[c[0].removesuffix(".yaml") for c in CASES])
def test_a_shipped_config_boots_with_its_skipped_sizing_forwards_checked(tmp_path, config, repo, fewest, pinned):
    path = REPO / "configs" / config
    if torch.cuda.device_count() < fewest:
        pytest.skip(f"{config} needs {fewest} GPUs")
    if not _cached(repo):
        pytest.skip(f"{repo} is not fully cached")
    shipped = yaml.safe_load(path.read_text())
    (group,) = shipped["node_groups"]
    if torch.cuda.device_count() < len(group["ranks"]):
        group["ranks"] = list(range(fewest))
        group["tp_size"] = fewest
        path = tmp_path / config
        path.write_text(yaml.safe_dump(shipped, sort_keys=False))
    server = _server_module()
    log = tmp_path / "server.log"
    env = {"HF_HUB_OFFLINE": "1", "MSTAR_CHECK_CAPTURE_SIZING": "1", "MSTAR_REQUIRE_ACCELERATOR_GRAPHS": "1"}
    with server.Server(REPO, path, log, env=env, startup_timeout=2400):
        pass
    failures = _failures(log.read_text(errors="replace"), pinned, len(group["ranks"]))
    print(f"{config} on {len(group['ranks'])} GPUs: {failures or 'checked'}")
    assert not failures, f"{config}: " + "; ".join(failures)


def _failures(log: str, pinned: list[str], ranks: int) -> list[str]:
    """What a server log of a boot under the check on ``ranks`` ranks shows wrong: a
    pinned bucket unchecked on some rank, a lean twin sized above its warm forward,
    or one left out of the plan."""
    lines = log.splitlines()
    # (worker, bucket) -> its warm forward's peak and what it was sized at, MiB
    checked = {
        (m.group(1), m.group(2)): (float(m.group(3)), float(m.group(4))) for m in map(CHECKED.search, lines) if m
    }
    unchecked = sorted({(f"worker_{rank}", label) for rank in range(ranks) for label in pinned} - set(checked))
    lean = {
        f"{worker} {label}": round(sized - warm, 2) for (worker, label), (warm, sized) in checked.items()
        if "lean=" in label and sized - warm > LEAN_SLACK_MIB
    }
    planned = [m.groups() for m in map(LEAN_PLANNED.search, lines) if m]
    failures = []
    if unchecked:
        failures.append(f"unchecked {unchecked}")
    if lean:
        failures.append(f"lean twins sized over {LEAN_SLACK_MIB} MiB above the warm forward, MiB: {lean}")
    if not planned or any(kept != of for _, _, kept, of in planned):
        failures.append(f"lean twins left out of the plan, (worker, runner, kept, of): {planned}")
    return failures
