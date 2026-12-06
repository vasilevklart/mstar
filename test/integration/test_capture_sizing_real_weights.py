"""Shipped configs boot from real weights under ``MSTAR_CHECK_CAPTURE_SIZING=1`` (GPU).

Capture sizing runs one eager forward a slot, slot 0 last, and sizes a bucket at
slot 0's: the first, on another slot, compiles and autotunes, so slot 0's is a
warm one (`mstar.engine.accelerator_graph_runner._warm_up`). That rests on slot 0's
later forwards asking for no more memory. The check runs them and fails startup
where one requests more at its peak than the forward that sized the bucket. Each
config here boots under it, with every bucket's capture required, and every rank
must log a check of every bucket it names: Qwen3-8B's mixed step of 128 rows and
4096 tokens peaked 64 MiB higher after its compiling forward than in it, so sized
at that forward it fails here.

A lean twin runs its full bucket's kernels, so it must also size within a few MiB
of its checked forward, and stay in the plan. The stream's cuBLAS workspace, which
each throwaway capture freed for the next forward to make again, put Qwen3-8B's lean
decode buckets 32 MiB above it, past their walk's lender, when a bucket's first
forward counted in its size. And every check must have read requested memory: read
as 0, it would compare nothing.

GLM-5.3-Flash runs its TP8 config at TP4 where only four GPUs are free; the buckets
are the config's either way. Skips unless the checkpoint is fully cached and the
ranks have GPUs of an H200's memory (140 GiB), which these were checked on: with
less, a plan may leave lean twins out, and GLM's weights alone nearly fill an 80 GB
GPU at TP4, with nothing wrong in sizing.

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
                     r"the ([\d.]+) MiB it sized the bucket at, and requested [\d.]+ MiB at their peak, against "
                     r"([\d.]+) MiB \(MSTAR_CHECK_CAPTURE_SIZING\)")
# the least memory, GiB, of the GPUs the ranks run on: an H200 has 140
SMALLEST_GPU_GIB = 135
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
    smallest = min(torch.cuda.get_device_properties(i).total_memory for i in range(len(group["ranks"]))) / 2**30
    if smallest < SMALLEST_GPU_GIB:
        pytest.skip(f"{config} was checked on GPUs of {SMALLEST_GPU_GIB} GiB or more, not {smallest:.0f}")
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
    pinned bucket unchecked on some rank, a check that read no requested memory, a
    lean twin sized above its warm forward, or one left out of the plan."""
    lines = log.splitlines()
    # (worker, bucket) -> its checked forward's peak, what it was sized at, and what
    # the forward sizing it requested at its peak, MiB
    checked = {
        (m.group(1), m.group(2)): tuple(map(float, m.group(3, 4, 5))) for m in map(CHECKED.search, lines) if m
    }
    unchecked = sorted({(f"worker_{rank}", label) for rank in range(ranks) for label in pinned} - set(checked))
    unread = sorted(f"{worker} {label}" for (worker, label), (_, size, asked) in checked.items() if size and not asked)
    lean = {
        f"{worker} {label}": round(sized - warm, 2) for (worker, label), (warm, sized, _) in checked.items()
        if "lean=" in label and sized - warm > LEAN_SLACK_MIB
    }
    planned = [m.groups() for m in map(LEAN_PLANNED.search, lines) if m]
    failures = []
    if unchecked:
        failures.append(f"unchecked {unchecked}")
    if unread:
        failures.append(f"checked with no requested memory read: {unread}")
    if lean:
        failures.append(f"lean twins sized over {LEAN_SLACK_MIB} MiB above the warm forward, MiB: {lean}")
    if not planned or any(kept != of for _, _, kept, of in planned):
        failures.append(f"lean twins left out of the plan, (worker, runner, kept, of): {planned}")
    return failures
