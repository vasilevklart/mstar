"""Invariants a deployment keeps when it is served, whatever the model or config.

Each test holds for every request mix or shipped config at once, through the code the server runs, rather than for
one model. Reviews kept finding code that passed its own tests and failed when served: a pool that admitted requests
it then couldn't grow (#398's long-context MTP config hung), and a refusal that fired on data-parallel replicas
(#1644). The admission tests hold the KV pool to the layout a request declares; whether a model's layout declares the
rows its verify blocks write is the state layer's to give, and #398's test_verify_footprint.py checks it for every
shipped drafting config. The layout test catches #1644's class for the next config too.
"""

from __future__ import annotations

import copy
import logging
import random
import sys
from types import SimpleNamespace
from typing import NamedTuple

sys.path.insert(0, ".")

import pytest
import torch
import yaml
from test_kv_prefix_lease import _StubTransfer
from test_startup_graph_validation import (  # noqa: F401, the fixture
    SHIPPED_CONFIGS,
    _drop_stubbed_imports,
    _start_conductor,
    build_shipped_model,
)

from mstar.engine.resources import StepRunner
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig, PrefixSpan, StreamLayout
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.step import Segment, StepContext
from mstar.model.base import serving_resources

NODE, LABEL, LOOP, PAGE = "LLM", "main", "decode_loop", 16
LOGGER = "mstar.engine.resources.kv.manager"


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


# -- admission liveness --------------------------------------------------------------------------------------------


class _Request(NamedTuple):
    rid: str
    prompt: int
    cap: int      # tokens it decodes: its loop's cap
    block: int    # entries one decode step writes: 1, or a verify block of k + 1 that keeps 1 to k + 1 of them
    keeps: int | None = None    # entries each step keeps; None: a random 1 to block


def _mix(rng: random.Random, n: int, window: int) -> list[_Request]:
    """``n`` requests of random prompts, lengths and verify blocks, each inside ``window``."""
    requests = []
    for i in range(n):
        block = rng.choice((1, 1, 2, 3, 4, 6))
        prompt = rng.randint(1, window // 2)
        requests.append(_Request(f"r{i}", prompt, rng.randint(1, window - prompt - block), block))
    return requests


def _ctx(rid: str, walk: str) -> StepContext:
    return StepContext(request_ids=(rid,), graph_walk=walk, slot=0, capture=False)


def _step(kv: KVManager, rid: str, walk: str, span: int) -> bool:
    """One step of ``span`` entries for ``rid``, as the engine runs it: False where its admit is refused."""
    step, ctx = KVStep(segments=(Segment(rid, LABEL, span),)), _ctx(rid, walk)
    if not kv.admit(step, ctx).ok:
        kv.rollback_admit(step, ctx)
        return False
    kv.plan(step, ctx)
    kv.commit(step, ctx)
    return True


def _serve(kv: KVManager, requests: list[_Request], rng: random.Random) -> tuple[list[str], int]:
    """Admit ``requests`` through the engine's runner and step them in a random order until each has decoded its cap
    or nothing can move. Each is guaranteed (no drop can free it and there are no host pages), so admission reserves
    its footprint and nothing takes a page back. Returns the order they finished in, and the most requests that waited
    for room at once."""
    runner = StepRunner({"kv": kv}, node_resources={NODE: ["kv"]})
    waiting, running, kept, done, queued = list(requests), {}, {}, [], 0
    for request in requests:
        kv.ingest_request(request.rid, KVReqConfig(
            kv_layout={LABEL: StreamLayout(
                spans=(PrefixSpan(request.prompt, request.prompt, "prefill"),), growth=((LOOP, 1),),
                # a verify block writes k entries past what a step keeps, and the layout reserves them
                scratch=request.block - 1,
            )},
            loop_caps={LOOP: request.cap}, rebuildable=False,
        ))
    while waiting or running:
        moved = False
        runner.admit_waiting(lambda rid, node: None)
        for request in list(waiting):
            if runner.admit_retrieve(request.rid, NODE, "prefill", None).ready:
                assert _step(kv, request.rid, "prefill", request.prompt), f"{request} was admitted, then refused"
                waiting.remove(request)
                running[request.rid], kept[request.rid], moved = request, 0, True
        queued = max(queued, len(waiting))
        for rid in rng.sample(sorted(running), len(running)):
            request = running[rid]
            if not _step(kv, rid, "decode", request.block):
                continue
            # the sampler keeps 1 to block entries, never past the cap, and the rest are taken back
            keep = min(request.keeps or rng.randint(1, request.block), request.cap - kept[rid])
            if keep < request.block:
                kv.correct_len(rid, LABEL, keep - request.block)
            kept[rid] += keep
            moved = True
            if kept[rid] == request.cap:
                runner.remove_request(rid)
                del running[rid]
                done.append(rid)
        kv.assert_pages_conserved()
        assert moved, (
            f"no request can move: {sorted(running)} hold their reservations and are refused their next step, "
            f"{[r.rid for r in waiting]} wait; free {kv._arena.num_free} of {kv.config.max_num_pages} pages"
        )
    return done, queued


@pytest.mark.parametrize("seed", range(12))
def test_every_admitted_request_finishes_and_no_step_writes_past_its_reservation(seed, caplog):
    """Random mixes of plain and verifying requests on a pool that holds a few of them, each layout declaring its
    verify block's rows as scratch: every request the runner admits decodes to its cap, and no step takes a page past
    the footprint admission reserved for it."""
    rng = random.Random(seed)
    window = 32 * PAGE
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=window,
            # the sink page and two to four full-length requests
            max_num_pages=1 + rng.randint(2, 4) * (window // PAGE + 1), page_size=PAGE,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device("cpu"), dtype=torch.float32,
    )
    kv.local_loops = {LOOP}
    requests = _mix(rng, 24, window)

    with caplog.at_level(logging.ERROR, logger=LOGGER):
        done, queued = _serve(kv, requests, rng)

    assert queued > len(requests) // 2, "the pool never filled, so admission was never tested"
    assert sorted(done) == sorted(r.rid for r in requests)
    assert not caplog.records, caplog.text
    assert kv._arena.num_free == kv.config.max_num_pages - 1, "pages are still held once every request finished"


def test_verifying_requests_reserved_to_the_pools_last_page_all_finish():
    """The way #398's config hung, at its smallest: requests whose kept entries end a page, in a pool their
    reservations fill to the last page. Each one's last verify block writes past that page, and a pool that reserved
    only the kept entries admits five where three fit, every one of which then waits for a page no other can free."""
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=4 * PAGE, max_num_pages=1 + 15, page_size=PAGE,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device("cpu"), dtype=torch.float32,
    )
    kv.local_loops = {LOOP}
    # 16 + 32 kept entries fill three pages, and a block of 4 writes 3 past them: four pages, three requests at once.
    # Each step keeps one entry, so the requests admitted together reach their last page together.
    requests = [_Request(f"r{i}", PAGE, 2 * PAGE, 4, keeps=1) for i in range(6)]

    done, _ = _serve(kv, requests, random.Random(0))

    assert sorted(done) == sorted(r.rid for r in requests)


# -- validation agrees with serving --------------------------------------------------------------------------------


class _AllocatingError(Exception):
    """A pool passed every refusal its constructor makes and would now allocate its pages."""


class _CountedAsSharedError(Exception):
    """A pool refused to build because it counted as read from another instance."""


def _allocates(*args, **kwargs):
    raise _AllocatingError


def _replicated(config: dict, replicas: int) -> dict:
    """``config`` with each node group's ranks run ``replicas`` times over, on new ranks: as many more data-parallel
    replicas, a layout validation must accept wherever it accepts the config."""
    groups = config["node_groups"]
    world = 1 + max(rank for group in groups for rank in group["ranks"])
    return {**config, "node_groups": [
        {**group, "ranks": [rank + world * r for r in range(replicas) for rank in group["ranks"]]} for group in groups
    ]}


# A bug on main: `resource_needs_remote_transfer` (mstar/distributed/communication.py) unions every replica's instance
# group, so a pool served by two data-parallel replicas counts as shared, though the conductor runs each request on one
# replica. These configs' pools keep a window of some layers or set prefix_cache_tp, which a shared pool refuses at
# build. #1644 counts routing units instead, and takes each out: a strict xfail that passes fails CI.
_SHARED_ACROSS_REPLICAS = {
    "command_a_plus_tp4", "command_a_plus_tp8", "muse_glimmer", "muse_glimmer_tp2", "qwen3omni_thinker_tp4_sp2",
    "ripple_65b_tp2", "ripple_65b_tp4",
}


_LAYOUTS = [
    param
    for path in SHIPPED_CONFIGS
    for param in (
        pytest.param(path, 1, id=f"{path.stem}-shipped"),
        pytest.param(path, 2, id=f"{path.stem}-dp_x2", marks=[pytest.mark.xfail(
            strict=True, raises=_CountedAsSharedError, reason="a pool on two replicas counts as shared (#1644)",
        )] if path.stem in _SHARED_ACROSS_REPLICAS else []),
    )
]


@pytest.mark.usefixtures("_drop_stubbed_imports")
@pytest.mark.parametrize(("config_path", "replicas"), _LAYOUTS)
def test_each_layout_validation_accepts_builds_its_kv_pools(config_path, replicas, tmp_path, monkeypatch):
    """Every shipped config passes the conductor's validation on twice its data-parallel replicas too, and on both
    layouts each worker's paged KV pools get past the refusals ``KVManager`` makes from the deployment's topology: a
    pool counted as shared, and its placement. A refusal that validation never runs fails the server at startup, as
    one fired on DP replicas (#1644). Each worker's joint group is built here from its TP and SP sizes, as the engine
    builds it; the engine's own checks before a pool (SP refusals, head sharding) aren't run."""
    config = yaml.safe_load(config_path.read_text())
    model = build_shipped_model(config, tmp_path, monkeypatch)
    pools = [
        spec for spec in serving_resources(model, config)
        if isinstance(getattr(spec, "config", None), PagedKVConfig) and spec.resource_class is KVManager
    ]
    if not pools:
        pytest.skip("no paged KV pool")
    path = tmp_path / config_path.name
    path.write_text(yaml.safe_dump(_replicated(config, replicas)))
    conductor = _start_conductor(model, str(path), tmp_path, monkeypatch)
    monkeypatch.setattr(manager_mod, "KVCache", _allocates)
    for worker in conductor.worker_ids:
        groups, graphs = conductor.parallel_config.per_worker_config[worker], conductor._per_worker_graphs[worker]
        on_worker = {node: wg for wg in graphs for node in wg.section.get_nodes()}
        for spec in pools:
            local = spec.nodes & on_worker.keys()
            if not local:
                continue
            # the engine sizes a pool over the group of its first local node
            graph = on_worker[min(local)]
            tp, sp = graph.axis_sizes["tp"], graph.axis_sizes["sp"]
            joint = SimpleNamespace(
                world_size=tp * sp, tp_group=SimpleNamespace(world_size=tp, rank=0),
                sp_group=SimpleNamespace(world_size=sp, rank=0),
            )
            try:
                KVManager(
                    cfg=copy.deepcopy(spec.config), name=spec.resource_key, joint_comm_group=joint,
                    transfer_engine_info=None, device=torch.device("cpu"), dtype=torch.float32,
                    needs_remote_transfer=groups.resource_needs_remote_transfer(spec.nodes, local), nodes=local,
                )
            except _AllocatingError:
                continue
            except ValueError as error:
                # both of KVManager's refusals of a shared pool name the replicas
                if "(replicas, or walks placed on other ranks)" in str(error):
                    raise _CountedAsSharedError(str(error)) from error
                raise
            pytest.fail(f"KV {spec.resource_key} built without allocating its pages")
