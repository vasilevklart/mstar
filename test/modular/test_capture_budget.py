"""CUDA graph capture leaves the largest eager step free.

Each runner used to capture every bucket it could, and its graph pool kept
whatever the captures took. Qwen3-Omni colocated on one H100 ended
capture with 3 MiB free, and every text request then failed with CUDA OOM in
the Thinker's prefill: a dropped bucket runs eager, and nothing had kept room
for it. The floor is the largest eager step of any runner on the device,
measured before any of them captures.
"""

from __future__ import annotations

import collections
import ctypes
import inspect
import os
import subprocess
import sys
from collections.abc import Collection
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, ".")

import pytest
import torch
import torch._dynamo.utils as dynamo_utils
from torch.distributed import ReduceOp

from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine import accelerator_graph_runner
from mstar.engine.accelerator_graph_backend import AcceleratorGraphPool
from mstar.engine.accelerator_graph_config import PiecewiseBatchedConfig
from mstar.engine.accelerator_graph_runner import (
    AcceleratorGraphRunner,
    CaptureCost,
    ExecutableMemory,
    GraphMemory,
    PiecewiseAcceleratorGraphRunner,
    plan_captures,
)
from mstar.engine.resources import BucketKey, CGSlotSpec, SubmoduleStep
from mstar.testing_utils.engine import make_engine, make_mgmt

_GIB = 2**30
_MIB = 2**20

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="a throwaway capture needs a GPU")


# a node with no float32 or cuDNN-search setting of its own
_NO_PRECISION = make_mgmt(SimpleNamespace(capture_cudnn_benchmark=False))


def _bucket(walk: str, bs: int, tokens: int) -> BucketKey:
    return BucketKey(graph_walk=walk, bs=bs, num_tokens=tokens)


def _sized(costs: dict) -> dict:
    """``costs`` without each walk's measurement, which only the plan reads."""
    return {bucket: cost._replace(executable=None) for bucket, cost in costs.items()}


_DECODE = _bucket("thinker_decode", 32, 32)
_PREFILL = _bucket("prefill_vision", 1, 16384)


class _Allocator:
    """What `_peak_of` reads off ``torch.accelerator``, moved by the stub
    forwards: the weights stay live (``LIVE`` allocated, a little less
    requested), and a forward peaks at what it allocated and requested above
    them. ``drained`` counts the drains of deferred frees (`_drain_frees`)."""

    LIVE, LIVE_REQUESTED = 3 * _GIB, 3 * _GIB - 4096

    def __init__(self):
        self.allocated, self.requested, self.drained = self.LIVE, self.LIVE_REQUESTED, 0

    def forward(self, allocated: int, requested: int) -> None:
        self.allocated = max(self.allocated, self.LIVE + allocated)
        self.requested = max(self.requested, self.LIVE_REQUESTED + requested)

    def reset_peak_memory_stats(self, device=None) -> None:
        self.allocated, self.requested = self.LIVE, self.LIVE_REQUESTED

    def drain(self, device) -> None:
        self.drained += 1

    def install(self, monkeypatch) -> None:
        self.drained = 0
        monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device=None: self.LIVE)
        monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda device=None: self.allocated)
        monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", self.reset_peak_memory_stats)
        monkeypatch.setattr(
            torch.accelerator, "memory_stats",
            lambda device=None: {
                "requested_bytes.all.current": self.LIVE_REQUESTED, "requested_bytes.all.peak": self.requested,
            },
        )
        monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
        monkeypatch.setattr(accelerator_graph_runner, "_drain_frees", self.drain)


_ALLOCATOR = _Allocator()


def _stub_forwards(
    ran: dict, key, peaks: list[int | tuple[int, int]], compiling: Collection[int] = (), out: Any = None,
):
    """A stub eager forward of bucket ``key``, whose n-th run on any slot, counted
    in ``ran``, peaks at ``peaks``' n-th entry (the last one past them) on the
    stub allocator: allocated and requested alike, or (allocated, requested).
    The runs ``compiling`` lists count a frame Dynamo compiled. It returns ``out``."""

    def forward(*_, **__) -> Any:
        n = ran[key] = ran.get(key, 0) + 1
        if n in compiling:
            dynamo_utils.curr_frame += 1
        peak = peaks[min(n, len(peaks)) - 1]
        _ALLOCATOR.forward(*(peak if isinstance(peak, tuple) else (peak, peak)))
        return out

    return forward


class _StubMeasuredRunner:
    """`size_captures` over the real warm-ups (`AcceleratorGraphRunner._warmed`)
    of stub forwards of ``steps``, ``_num_slots`` slots each (2).

    A bucket's forwards each peak at its step's ``peak``, or as `_stub_forwards`
    where ``peaks`` lists the bucket; ``compiling`` lists the bucket's forwards
    that compile. Each returns its step, which the stub capture reads, and a
    tensor of the step's ``kept`` bytes. ``forwards`` lists how many forwards
    each warm-up ran, as the forwards count them."""

    size_captures = AcceleratorGraphRunner.size_captures
    size_lent_captures = AcceleratorGraphRunner.size_lent_captures
    _sizing_order = AcceleratorGraphRunner._sizing_order
    NUM_WARMUP = AcceleratorGraphRunner.NUM_WARMUP
    _capture_stream = None

    def __init__(
        self, device: torch.device, steps: dict[BucketKey, CaptureCost],
        peaks: dict[BucketKey, list[int | tuple[int, int]]] = {}, compiling: dict[BucketKey, set[int]] = {},
    ):
        self._steps = steps
        self._peaks = peaks
        self._compiling = compiling
        self._ran: dict[BucketKey, int] = {}
        self._device = device
        self._autocast_dtype = None
        self._submodule_name = "Thinker"
        self._resident = None
        self._num_slots = 2
        self._capture_costs = {}
        self._lent = set()
        self._executables = {}
        trivial = CommGroup.trivial()
        self._comm_group = JointGroups(tp_group=trivial, sp_group=trivial, instance=trivial)
        # what the real warm-up reaches: padding rows, a node that declares no step, no inputs
        self._dummy_rows = SimpleNamespace(
            ensure=lambda key, bs: list(range(-bs, 0)), reset=lambda rids, free=False: None,
        )
        self._dummy_engine_inputs = lambda rids, walk: SimpleNamespace(per_request_info={})
        self._submodule = SimpleNamespace(declare_step=lambda **_: None, preprocess=lambda **_: {})
        self._graph_backend = SimpleNamespace(set_device=lambda: None, synchronize=lambda: None)
        self.warmed: list[tuple[BucketKey, int]] = []
        self.forwards: list[int] = []

    def prepare_for_capture(self):
        config = SimpleNamespace(get_node_inputs=lambda bs, tokens: None, get_config_type=lambda: None)
        return [CGSlotSpec(bucket=b, slot=s, config=config) for b in self._steps for s in range(self._num_slots)]

    def _forward_for(self, spec):
        step = self._steps[spec.bucket]
        return _stub_forwards(
            self._ran, spec.bucket, self._peaks.get(spec.bucket, [step.peak]), self._compiling.get(spec.bucket, ()),
            {"cost": step, "kept": torch.empty(step.kept, dtype=torch.uint8)},
        )

    @contextmanager
    def _warmed(self, spec, forwards, *, warm=False, checked=0):
        self.warmed.append((spec.bucket, spec.slot))
        before = self._ran.get(spec.bucket, 0)
        with AcceleratorGraphRunner._warmed(self, spec, forwards, warm=warm, checked=checked) as warmed:
            self.forwards.append(self._ran.get(spec.bucket, 0) - before)
            yield warmed


@pytest.fixture
def measured(monkeypatch):
    """Each sized bucket's cost, with the throwaway capture stubbed out."""
    runs = []

    def capture(capture, what, executable):
        _, cost = capture(pool=None)
        runs.append(cost)
        return None if cost.graph is None else GraphMemory(cost.graph, cost.outside)

    monkeypatch.setattr(accelerator_graph_runner, "_capture_thrown_away", capture)
    # put back the Dynamo frame count `_stub_forwards` moves on
    monkeypatch.setattr(dynamo_utils, "curr_frame", dynamo_utils.curr_frame)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (50 * _GIB, 80 * _GIB))
    _ALLOCATOR.install(monkeypatch)
    # the stub forwards return their step: its cost is the capture's
    monkeypatch.setattr(
        accelerator_graph_runner, "capture_into_graph",
        lambda run, pool, device, autocast_dtype, **_: (None, run()["cost"]),
    )
    return runs


def test_every_bucket_is_measured_once_before_any_capture(measured):
    """The first spec in capture order is a 32-row decode; the one-row 16k-token
    prefill behind it peaks ten times higher. Measuring only the first would
    set the floor far too low."""
    steps = {_DECODE: CaptureCost(_GIB // 10, _GIB // 5, 0, 2), _PREFILL: CaptureCost(_GIB, 2 * _GIB, 0, 2)}

    kept = _StubMeasuredRunner(torch.device("cuda", 0), steps).size_captures()

    assert measured == list(steps.values()), "each bucket is measured once, in capture order"
    assert _sized(kept) == steps, "every bucket's step must be kept to size its capture"


def test_a_walks_two_largest_buckets_are_captured_to_size_the_rest(measured):
    """Bagel's 29 buckets were each captured once to be sized, and thrown away.
    A walk runs one forward at every shape, so in the pool they share the
    smaller graphs fit in the scratch the largest leaves free: 132 MiB for the
    64-row decode, where the 4-row one took 54 MiB of a pool of its own."""
    walk = {
        _bucket("decode", 64, 64): CaptureCost(93 * _MIB, 133 * _MIB, _MIB, 2, 4 * _MIB),
        _bucket("decode", 32, 32): CaptureCost(46 * _MIB, 94 * _MIB, _MIB // 2, 2, 4 * _MIB),
        _bucket("decode", 8, 8): CaptureCost(13 * _MIB, 22 * _MIB, _MIB // 8, 2),
        _bucket("decode", 4, 4): CaptureCost(7 * _MIB, 54 * _MIB, _MIB // 16, 2),
    }
    largest, second, *smaller = walk

    costs = _sized(_StubMeasuredRunner(torch.device("cuda", 0), walk).size_captures())

    assert measured == [walk[largest], walk[second]], "only the walk's two largest buckets are captured to size it"
    for bucket in smaller:
        assert costs[bucket] == walk[bucket]._replace(graph=132 * _MIB + walk[bucket].kept, outside=4 * _MIB), (
            "a smaller bucket takes the largest's scratch and executable memory, and adds its own outputs"
        )


def test_a_walk_whose_second_bucket_takes_more_than_its_largest_is_captured_whole(measured):
    """Chatterbox's CFG decode takes 24 MiB at 32 rows and 56 MiB at 16, each
    in a pool of its own. Sized by the largest, the walk would be planned at
    24 MiB."""
    walk = {
        _bucket("decode", bs, 2 * bs): CaptureCost(8 * bs * _MIB // 32, graph * _MIB, 0, 2)
        for bs, graph in ((32, 24), (16, 56), (8, 34), (4, 34))
    }

    costs = _sized(_StubMeasuredRunner(torch.device("cuda", 0), walk).size_captures())

    assert measured == list(walk.values())
    assert costs == walk, "a walk that doesn't nest keeps each bucket's own size"


def test_a_bucket_that_peaks_above_its_walks_first_is_captured_too(measured):
    """Capture order leads with batch size, not with the eager peak: Bagel's
    prefill of 4 rows comes first and peaks at 278.0 MiB, and the 1-row prefill
    of the same 2048 tokens, far down the order, peaks at 278.8."""
    walk = {
        _bucket("prefill_text", 4, 2048): CaptureCost(2780 * _MIB // 10, 336 * _MIB, 0, 2),
        _bucket("prefill_text", 4, 1024): CaptureCost(139 * _MIB, 206 * _MIB, 0, 2),
        _bucket("prefill_text", 4, 512): CaptureCost(70 * _MIB, 132 * _MIB, 0, 2),
        _bucket("prefill_text", 1, 2048): CaptureCost(2788 * _MIB // 10, 340 * _MIB, 0, 2),
        _bucket("prefill_text", 1, 1024): CaptureCost(140 * _MIB, 206 * _MIB, 0, 2),
    }
    first, second, between, higher, after = walk

    costs = _StubMeasuredRunner(torch.device("cuda", 0), walk).size_captures()

    assert measured == [walk[first], walk[second], walk[higher]], "a bucket that peaks above every one before it"
    assert costs[between].graph == walk[first].graph
    assert costs[after].graph == walk[higher].graph, "the bucket with the largest peak sizes the ones after it"


def test_a_walk_whose_largest_cannot_be_captured_is_sized_by_the_next(measured):
    """A largest bucket that runs out of memory in its capture has no scratch
    to lend. The next ones down may still fit, and are captured to find out."""
    walk = {
        _bucket("prefill_vision", 1, 16384): CaptureCost(3 * _GIB, None, 0, 2),
        _bucket("prefill_vision", 1, 4096): CaptureCost(_GIB, _GIB, 0, 2),
        _bucket("prefill_vision", 1, 2048): CaptureCost(_GIB // 2, _GIB // 2, 0, 2),
        _bucket("prefill_vision", 1, 1024): CaptureCost(_GIB // 4, _GIB // 2, 0, 2),
    }
    *captured, smallest = walk

    costs = _StubMeasuredRunner(torch.device("cuda", 0), walk).size_captures()

    assert measured == [walk[bucket] for bucket in captured]
    assert costs[smallest].graph == _GIB, "the smallest is sized by the largest bucket that did capture"


@pytest.mark.parametrize(("room", "captured", "planned"), [(8192, 2, 6), (1024, 6, 3)], ids=["roomy", "short"])
def test_a_plan_that_leaves_a_graph_out_sizes_each_bucket_by_its_own_capture(
    measured, monkeypatch, room, captured, planned,
):
    """Qwen3-Omni's Code2Wav takes 7088 MiB at 32 rows, on a GPU with 2 GiB
    for graphs. Sized by it, every smaller bucket costs as much and stays out
    of the plan with it, where the 4, 2 and 1-row graphs fit in 799 MiB."""
    walk = {
        _bucket("code2wav_chunk", bs, 0): CaptureCost(graph * _MIB // 2, graph * _MIB, bs * _MIB // 8, 1)
        for bs, graph in ((32, 7088), (16, 3168), (8, 1552), (4, 794), (2, 390), (1, 176))
    }
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: ((3544 + room) * _MIB, 80 * _GIB))
    runner = _StubMeasuredRunner(torch.device("cuda", 0), walk)
    runner._num_slots = 1
    engine = make_engine(_device=torch.device("cuda", 0), _submodules={"Code2Wav": _NO_PRECISION})

    plan = engine._plan_captures({"Code2Wav": runner}, {"Code2Wav": {}})

    assert len(measured) == captured, "two captures size the walk while every graph fits, and each its own when not"
    assert plan.buckets["Code2Wav"] == set(list(walk)[-planned:])
    assert runner.forwards[len(walk):] == [0] * (captured - 2), "a later capture needs no second warm-up"


@pytest.mark.parametrize(
    ("wanted", "peer_wanted", "captured"), [(False, False, 2), (False, True, 4), (True, False, 4)],
    ids=["neither", "the_peer", "this_rank"],
)
def test_a_tp_group_sizes_its_buckets_again_together(measured, wanted, peer_wanted, captured):
    """Whether a plan leaves a graph out depends on the memory free on its own
    rank. A rank that sized again alone would plan on each bucket's own size
    while its peer still planned on the largest's."""
    walk = {
        _bucket("decode", bs, bs): CaptureCost(bs * _MIB, 2 * bs * _MIB, 0, 2) for bs in (16, 8, 4, 2)
    }
    runner = _StubMeasuredRunner(torch.device("cpu"), walk)
    runner.size_captures()
    runner._comm_group.instance = _PeerGroup([peer_wanted])

    costs = _sized(runner.size_lent_captures(wanted))

    assert len(measured) == captured, "a group's ranks capture their lender-sized buckets together or not at all"
    assert (costs == walk) == (captured == 4)


def test_a_regions_inputs_and_outputs_count_outside_its_pool(monkeypatch):
    """A region's graph copies its outputs into buffers outside the pool, and
    reads inputs from there, a set per graph. The pool a capture took is all
    scratch: a smaller bucket takes it whole and adds its own buffers."""
    monkeypatch.setattr(
        accelerator_graph_runner, "_capture_thrown_away", lambda capture, what, executable: GraphMemory(60 * _MIB, 0),
    )
    captured = []

    def size(peak: int, kept: int) -> tuple[CaptureCost, bool]:
        cost, lent = accelerator_graph_runner._size_in_walk(
            captured, CaptureCost(peak * _MIB, None, kept * _MIB, 1), False, None, "", ExecutableMemory(),
        )
        return cost._replace(executable=None), lent

    assert size(peak=8, kept=4) == (CaptureCost(8 * _MIB, 64 * _MIB, 4 * _MIB, 1), False)
    assert size(peak=4, kept=2) == (CaptureCost(4 * _MIB, 62 * _MIB, 2 * _MIB, 1), False)
    assert size(peak=2, kept=1) == (CaptureCost(2 * _MIB, 61 * _MIB, _MIB, 1), True)


def test_every_slot_is_warmed_before_any_capture(measured):
    """A slot's first plan builds state of its own: FlashInfer's graph wrappers,
    and a 512 MiB workspace for the Talker's second slot. Warmed at slot 0 only,
    that came after free memory was read, and the Talker's capture took 844 MiB
    against 98 predicted."""
    runner = _StubMeasuredRunner(torch.device("cuda", 0), {_DECODE: CaptureCost(_GIB, 2 * _GIB, 0, 2)})

    runner.size_captures()

    assert runner.warmed == [(_DECODE, 1), (_DECODE, 0)], "every slot must be warmed before the plan reads free memory"


def test_a_spec_is_warmed_up_to_size_it_and_not_again_to_capture_it(measured, monkeypatch):
    """Sizing runs each slot's forward once, slot 0 last. Capture ran each twice
    more before its real capture, as it had to when nothing ran before it: 5 s
    of the 10 s sizing added to Bagel's 66 s boot."""
    runner = _StubMeasuredRunner(torch.device("cuda", 0), {_DECODE: CaptureCost(_GIB, 2 * _GIB, 0, 2)})
    runner._memory_pool = None
    runner._build_slot_from_capture = lambda **slot: slot
    runner.size_captures()
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        accelerator_graph_runner, "capture_into_graph", lambda run, pool, device, autocast_dtype, **_: (None, {}),
    )

    for spec in runner.prepare_for_capture():
        AcceleratorGraphRunner._capture_one(runner, spec, forwards=0)

    assert runner.forwards == [1, 1, 0, 0], "a spec sizing warmed up is captured without another forward"


def _decode_walk() -> dict[BucketKey, CaptureCost]:
    """Four decode buckets, largest first, whose eager peaks and graphs nest: 1 MiB a row and 2."""
    return {_bucket("decode", bs, bs): CaptureCost(bs * _MIB, 2 * bs * _MIB, 0, 2) for bs in (16, 8, 4, 2)}


def _refused(*_, **__):
    raise AssertionError("read with the check off")


def test_the_check_runs_a_forward_more_whatever_the_warm_ups(measured, monkeypatch):
    """With one warm-up a forward, the check's forwards came to none, and it
    passed every boot it never ran."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", "1")
    runner = _StubMeasuredRunner(torch.device("cuda", 0), _decode_walk())
    runner.NUM_WARMUP = 1

    runner.size_captures()

    # slot 1's forward, slot 0's and its checked one, then slot 1's checked one
    assert runner.forwards == [1, 2, 1] * len(_decode_walk())


def test_a_one_slot_bucket_runs_no_checked_forward(measured, monkeypatch):
    """A lone slot's own warm-ups size its bucket, with no other slot to hold
    to that size, so the check adds no forward to it."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", "1")

    def checked(*_):
        raise AssertionError("a lone slot was checked against its own size")

    monkeypatch.setattr(accelerator_graph_runner, "_check_sizing", checked)
    runner = _StubMeasuredRunner(torch.device("cuda", 0), _decode_walk())
    runner._num_slots = 1

    runner.size_captures()

    assert runner.forwards == [runner.NUM_WARMUP] * len(_decode_walk())


@pytest.mark.parametrize("allocator", ["mstar_sim", "cudaMallocAsync"])
def test_the_check_refuses_an_allocator_that_counts_no_requested_bytes(measured, monkeypatch, allocator):
    """mstar_sim reports no requested bytes, and cudaMallocAsync reports them
    as 0: read anyway, both read as 0, and the check passed every boot,
    comparing nothing."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", "1")
    if allocator == "mstar_sim":  # its stats are a defaultdict(int), as `mstar_sim.cuda.memory_stats` keeps them
        monkeypatch.setattr(
            torch.accelerator, "memory_stats",
            lambda device=None: collections.defaultdict(int, {"allocated_bytes.all.peak": 0}),
        )
    else:
        monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    runner = _StubMeasuredRunner(torch.device("cuda", 0), _decode_walk())

    with pytest.raises(RuntimeError, match="MSTAR_CHECK_CAPTURE_SIZING .* does not report them here"):
        runner.size_captures()


def test_each_slot_runs_one_forward_and_slot_0_last(measured, monkeypatch):
    """GLM-5.3-Flash at TP4 on H200 ran four eager forwards a bucket to size it,
    two a slot: 40 s of a 100 s boot, for 110 buckets of two slots. A second
    slot's first forward compiled nothing the first slot's had not, on it or on
    Qwen3-8B, so slot 0's runs warm after the other's. One slot runs two, as before."""
    walk = _decode_walk()
    runner = _StubMeasuredRunner(torch.device("cuda", 0), walk)
    # the check is off: sizing reads no requested bytes and synchronizes for none
    monkeypatch.setattr(torch.accelerator, "memory_stats", _refused)

    runner.size_captures()

    assert runner.warmed == [(bucket, slot) for bucket in walk for slot in (1, 0)], "slot 0 runs warm, last"
    assert runner.forwards == [1, 1] * len(walk)
    assert _ALLOCATOR.drained == 0, "with the check off, sizing drains no frees"

    alone = _StubMeasuredRunner(torch.device("cuda", 0), walk)
    alone._num_slots = 1
    alone.size_captures()
    assert alone.warmed == [(bucket, 0) for bucket in walk]
    assert alone.forwards == [2] * len(walk)


def test_sizing_sees_a_fullgraph_compile():
    """Parakeet's step compiles with ``fullgraph=True``, which Dynamo's
    ``counters["frames"]`` leaves out: a slot 0 that compiled one has to show it
    all the same, and a cached one has to show nothing."""
    region = torch.compile(lambda x: torch.relu(x) + 1, backend="eager", fullgraph=True, dynamic=False)
    before = accelerator_graph_runner._dynamo_frames()
    region(torch.ones(3))
    compiled = accelerator_graph_runner._dynamo_frames()
    region(torch.ones(3))

    assert compiled != before
    assert accelerator_graph_runner._dynamo_frames() == compiled


def test_a_slot_0_that_compiles_after_all_runs_a_forward_more_to_size_its_bucket(measured):
    """Each slot plans its own dummy rows, and a compiled forward can guard on
    them: Pi05's batched forward keys its actions by request id. Its slot 0
    then compiles too, and a compiling forward can peak above a warm one or
    below it (near 2 GB autotuning against 10 MiB after on Qwen3.5-9B's
    decode, 320 against 384 MiB on Qwen3-8B), so the forward after it alone
    sizes the bucket."""
    mixed, decode = _bucket("mixed", 128, 4096), _bucket("decode", 64, 64)
    runner = _StubMeasuredRunner(
        torch.device("cuda", 0),
        {mixed: CaptureCost(384 * _MIB, 0, 0, 2), decode: CaptureCost(95 * _MIB, 0, 0, 2)},
        {mixed: [320 * _MIB, 2 * _GIB, 384 * _MIB]},
        {mixed: {1, 2}, decode: {1}},
    )

    costs = runner.size_captures()

    assert runner.forwards == [1, 2, 1, 1], "only the slot 0 that compiled runs a forward more"
    assert (costs[mixed].peak, costs[decode].peak) == (384 * _MIB, 95 * _MIB)


@pytest.mark.parametrize("slots", [2, 1])
def test_a_bucket_is_sized_at_a_warm_forward_not_its_compiling_one(measured, slots):
    """A first forward compiles and autotunes, and may peak below a later one.
    Qwen3-8B's mixed step of 128 rows and 4096 tokens peaked at 320 MiB compiling
    and 384 MiB after: sized by the compiling forward, it would have been 64 MiB short."""
    mixed = _bucket("mixed", 128, 4096)
    runner = _StubMeasuredRunner(
        torch.device("cuda", 0), {mixed: CaptureCost(384 * _MIB, 0, 0, slots)}, {mixed: [320 * _MIB, 384 * _MIB]},
    )
    runner._num_slots = slots

    assert runner.size_captures()[mixed].peak == 384 * _MIB


@pytest.mark.parametrize("slots", [2, 1])
def test_a_peak_only_a_compiling_forward_reaches_leaves_the_floor_alone(measured, slots):
    """With nothing cached, Qwen3.5-9B's decode steps of 2 and 4 rows peaked near
    2 GB on their first forward, autotuning, and at 10 MiB after; its largest warm
    step took 544 MiB. Every bucket has compiled before graphs take memory, so that
    peak never comes back beside them: counted, it would have taken 1.4 GB from them."""
    prefill, decode = _bucket("prefill_vision", 4, 4096), _bucket("decode", 4, 4)
    runner = _StubMeasuredRunner(
        torch.device("cuda", 0),
        {prefill: CaptureCost(544 * _MIB, 0, 0, slots), decode: CaptureCost(10 * _MIB, 0, 0, slots)},
        {decode: [2004 * _MIB, 10 * _MIB]},
    )
    runner._num_slots = slots

    costs = runner.size_captures()

    assert costs[decode].peak == 10 * _MIB
    assert plan_captures({"LLM": costs}, free=8 * _GIB).floor == 544 * _MIB


def test_a_torch_without_dynamos_frame_count_sizes_as_if_slot_0_compiled(measured, monkeypatch):
    """Whether slot 0 compiled is read off a private Dynamo global,
    ``curr_frame``. A torch without it must neither fail every boot nor size a
    bucket at a forward that may have compiled: slot 0 runs one forward more."""
    monkeypatch.delattr(dynamo_utils, "curr_frame")
    walk = _decode_walk()
    runner = _StubMeasuredRunner(torch.device("cuda", 0), walk)

    runner.size_captures()

    assert runner.forwards == [1, 2] * len(walk)


class _CompiledPeer:
    """The other rank of two, whose slot 0 compiled after all (every flag it
    is asked for is set) and whose sizes are this rank's."""

    world_size = 2

    def barrier(self):
        pass

    def agree(self, values, op):
        return [1] if len(values) == 1 else list(values)


def test_a_slot_0_whose_peer_compiled_runs_a_forward_more_with_it(measured, monkeypatch):
    """Where slot 0 compiled on another rank only, this rank runs the forward
    more too: skipped, it would leave the peer's forward, which may hold
    collectives, waiting on it, and size its bucket at another forward."""
    monkeypatch.setattr(accelerator_graph_runner, "_checks_sizing", lambda comm_group: False)
    walk = _decode_walk()
    runner = _StubMeasuredRunner(torch.device("cuda", 0), walk)
    runner._comm_group.instance = _CompiledPeer()

    runner.size_captures()

    assert runner.forwards == [1, 2] * len(walk), "its peer's slot 0 compiled, though its own compiled nothing"


def _region_runner(
    peaks: list[int | tuple[int, int]], compiling: Collection[int] = (),
) -> tuple[PiecewiseAcceleratorGraphRunner, list[tuple[int, int, int]]]:
    """A real region runner on the CPU, of shapes of 2 rows and 1, two slots
    each, whose region peaks as `_stub_forwards`, counted by its rows; and the
    list it fills as it sizes: each shape's rows, slot, and how many forwards
    its warm-up ran, as the region counts them."""
    ran: dict[int, int] = {}

    def region(call):
        rows = len(call.engine_inputs.request_ids)
        return _stub_forwards(ran, rows, peaks, compiling, {"y": torch.zeros(rows)})()

    runner = PiecewiseAcceleratorGraphRunner(
        label="region", config=PiecewiseBatchedConfig(
            capture_fn=region, make_static_inputs=lambda shape: {}, declare_step=None, seq_len=64,
            capture_batch_sizes=[1, 2],
        ),
        resources={}, step_runner=SimpleNamespace(
            build_accelerator_graph_buffers=lambda *_, **__: None, ingest_capture_row=lambda rid: None,
        ),
        device=torch.device("cpu"), autocast_dtype=None, num_slots=2,
    )
    runner.prepare_for_capture()
    # as where the step stages into a reused host buffer (``force_double_buffer``)
    runner._num_slots = 2
    runner._graph_backend = SimpleNamespace(set_device=lambda: None, synchronize=lambda: None)
    warmed, real = [], runner._warmed

    @contextmanager
    def counted(shape, slot, forwards, **kwargs):
        before = ran.get(shape.bs, 0)
        with real(shape, slot, forwards, **kwargs) as region_warmed:
            warmed.append((shape.bs, slot, ran[shape.bs] - before))
            yield region_warmed

    runner._warmed = counted
    return runner, warmed


@pytest.fixture
def regions_captured(monkeypatch):
    """A region's throwaway captures stubbed out, each 2 MiB, running no forward."""
    monkeypatch.setattr(
        accelerator_graph_runner, "capture_with_static_outputs",
        lambda run, warm_outputs, pool, device, autocast_dtype, **_: (None, CaptureCost(0, 2 * _MIB, 0, 2)),
    )


@pytest.mark.parametrize(("check", "compiles"), [("0", False), ("1", False), ("0", True), ("1", True)])
def test_a_regions_two_slots_run_one_forward_each_and_slot_0_last(
    measured, regions_captured, monkeypatch, check, compiles,
):
    """A region gets a second slot where its step touches a resource that stages
    into a reused host buffer (``force_double_buffer``), and sizes its slots as a
    graph runner does (`test_each_slot_runs_one_forward_and_slot_0_last`): one
    forward each, slot 0 last and warm, so slot 0's sizes the shape, with one
    forward more where it compiled after all, and on every slot where the group
    checks sizing: slot 0's right after the forward that sizes the shape, slot
    1's after that. Sized at its compiling forward, Qwen3-8B's mixed step would
    have been 64 MiB short."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", check)
    peaks = [320 * _MIB, 2 * _GIB, 384 * _MIB] if compiles else [320 * _MIB, 384 * _MIB]
    runner, warmed = _region_runner(peaks, {2} if compiles else ())

    costs = runner.size_captures()

    checked = int(check)
    assert warmed == [
        (2, 1, 1), (2, 0, 1 + checked + compiles), *[(2, 1, 1)] * checked,
        (1, 1, 1), (1, 0, 1 + checked + compiles), *[(1, 1, 1)] * checked,
    ], "slot 0 runs warm, last"
    assert [cost.peak for cost in costs.values()] == [384 * _MIB] * 2


def test_the_check_fails_a_region_whose_slot_1_requests_more_than_slot_0_sized(
    measured, regions_captured, monkeypatch,
):
    """A region's slot sized by slot 0's forward gets no room past it, so the
    check holds every slot's warm forward to it, as a graph runner's
    (`test_the_check_holds_every_slot_to_the_forward_that_sized_the_bucket`)."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", "1")
    # 2 rows: slot 1's forward, slot 0's that sizes the shape and its checked one, then slot 1's checked one
    runner, _ = _region_runner([64 * _MIB, 64 * _MIB, 64 * _MIB, 96 * _MIB])

    with pytest.raises(RuntimeError, match=r"region bs=2 total_tokens=128: slot 1's checked .* 33554432 bytes more"):
        runner.size_captures()


def test_the_check_fails_the_boot_where_a_warm_forward_requests_more_than_the_sizing_one(
    measured, monkeypatch, caplog,
):
    """MSTAR_CHECK_CAPTURE_SIZING=1 runs a warm forward more on every slot, and
    fails the boot where one requests more memory at its peak than the forward
    that sized the bucket: a step that allocates more on a later call than on the
    one sizing it would get a floor below it. Requested memory is unrounded, so
    the check can take no slack. Counted in whole cached blocks, Qwen3.5-9B's
    vision blocks of 2048 tokens peaked at 68 MiB and then 69 on equal forwards,
    and three such blocks could put 3 MiB between them, where 2 MiB of real growth
    could hide in one. It logs each bucket it checked, so a boot under it shows it
    ran, and a failure reads as the check's, not as a step that could not run.
    Each forward's baseline is read with the frees other streams left pending
    retired (`_drain_frees`): counted there, they would come off its peak."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", "1")
    walk = _decode_walk()
    smallest = list(walk)[-1]

    runner = _StubMeasuredRunner(torch.device("cuda", 0), walk)
    with caplog.at_level("INFO", logger=accelerator_graph_runner.logger.name):
        costs = runner.size_captures()
    assert runner.forwards == [1, 2, 1] * len(walk), "every slot runs a checked forward"
    assert costs[smallest].peak == 2 * _MIB, "the check's forward sizes nothing"
    assert sum("MSTAR_CHECK_CAPTURE_SIZING" in r.getMessage() for r in caplog.records) == len(walk)
    # slot 1's first forward is compared with nothing
    assert _ALLOCATOR.drained == 3 * len(walk), "every compared baseline is read with no free pending"

    # a bucket's forwards: slot 1's, slot 0's that sizes it and its checked one, the throwaway capture's,
    # slot 1's checked one
    rounded = _StubMeasuredRunner(
        torch.device("cuda", 0), walk,
        {smallest: [2 * _MIB, 2 * _MIB, (5 * _MIB, 2 * _MIB), 2 * _MIB, (5 * _MIB, 2 * _MIB)]},
    )
    assert rounded.size_captures()[smallest].peak == 2 * _MIB, "3 MiB of whole blocks is no short size"

    grown = _StubMeasuredRunner(
        torch.device("cuda", 0), walk,
        {smallest: [2 * _MIB, 2 * _MIB, (2 * _MIB, 2 * _MIB + _MIB // 2), 2 * _MIB, 2 * _MIB]},
    )
    grew = r"decode\[bs=2,tokens=2\]: slot 0's checked .*requested 524288 bytes more than the 2.00 MiB"
    with pytest.raises(RuntimeError, match=grew) as failed:
        grown.size_captures()
    assert "eagerly" not in str(failed.value), "a failed check is no step that could not run"


def test_the_check_holds_every_slot_to_the_forward_that_sized_the_bucket(measured, monkeypatch):
    """Slot 0's forward sizes the bucket for every slot, so a slot whose
    forward takes more finds no room for it: 96 MiB of scratch on slot 1
    against 64 on slot 0 passed a check of slot 0's forwards alone."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", "1")
    decode = _bucket("decode", 2, 2)
    # slot 1's forward, slot 0's that sizes the bucket and its checked one, the throwaway capture's, then slot
    # 1's checked one
    runner = _StubMeasuredRunner(
        torch.device("cuda", 0), {decode: CaptureCost(64 * _MIB, 0, 0, 2)},
        {decode: [64 * _MIB, 64 * _MIB, 64 * _MIB, 64 * _MIB, 96 * _MIB]},
    )

    with pytest.raises(RuntimeError, match=r"decode\[bs=2,tokens=2\]: slot 1's checked .* 33554432 bytes more than"):
        runner.size_captures()


def test_the_check_sizes_a_bucket_at_the_forward_that_sizes_it_unchecked(measured, regions_captured, monkeypatch):
    """Unchecked, slot 0 sizes a bucket of two slots at the bucket's second
    forward. The check ran slot 1's checked forward right after its own, so
    there slot 0 sized the bucket at its third: a bucket whose second forward
    peaked below its third passed the check and was short unchecked. Slot 1's
    checked forward runs after slot 0's now, on a graph runner and on a region."""
    decode = _bucket("decode", 2, 2)
    peaks = [64 * _MIB, 64 * _MIB, 96 * _MIB]
    unchecked = _StubMeasuredRunner(torch.device("cuda", 0), {decode: CaptureCost(64 * _MIB, 0, 0, 2)}, {decode: peaks})
    assert unchecked.size_captures()[decode].peak == 64 * _MIB

    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", "1")
    checked = _StubMeasuredRunner(torch.device("cuda", 0), {decode: CaptureCost(64 * _MIB, 0, 0, 2)}, {decode: peaks})
    with pytest.raises(RuntimeError, match=r"decode\[bs=2,tokens=2\]: slot 0's checked .* 33554432 bytes more than "
                                           r"the 64.00 MiB"):
        checked.size_captures()

    region, _ = _region_runner(peaks)
    with pytest.raises(RuntimeError, match=r"region bs=2 total_tokens=128: slot 0's checked .* 33554432 bytes more "
                                           r"than the 64.00 MiB"):
        region.size_captures()


@pytest.mark.parametrize("here", ["1", "0"])
def test_the_ranks_of_a_group_check_and_fail_together(measured, monkeypatch, here):
    """A rank that failed alone would leave its peers' next collective waiting,
    and so would one that skipped the check's forwards, which may hold
    collectives, where only its peer set MSTAR_CHECK_CAPTURE_SIZING."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", here)
    runner = _StubMeasuredRunner(torch.device("cuda", 0), _decode_walk())
    # the peer checks, and its allocator counts requested bytes; every check fails there
    runner._comm_group.instance = _PeerGroup([True, False])

    with pytest.raises(RuntimeError, match=r"decode\[bs=16,tokens=16\]: .* on another rank"):
        runner.size_captures()


@pytest.mark.parametrize("here", ["1", "0"])
def test_a_rank_refuses_the_check_with_a_peer_whose_allocator_counts_no_requested_bytes(
    measured, monkeypatch, here,
):
    """Refused on the rank whose allocator can't count requested bytes alone
    (``PYTORCH_CUDA_ALLOC_CONF`` set apart there), the check left the other
    ranks waiting on that rank's next collective."""
    monkeypatch.setenv("MSTAR_CHECK_CAPTURE_SIZING", here)
    runner = _StubMeasuredRunner(torch.device("cuda", 0), _decode_walk())
    runner._comm_group.instance = _PeerGroup([True, True])

    with pytest.raises(RuntimeError, match="MSTAR_CHECK_CAPTURE_SIZING .* or on another rank"):
        runner.size_captures()


def test_a_sizing_step_that_fails_fails_the_boot(measured):
    """Qwen3-Omni colocated on a crowded GPU ran out of memory in an eager
    warm-up, and every CUDA call after it failed. Leaving the failed steps out
    of the plan would bring the floor to 0."""
    runner = _StubMeasuredRunner(torch.device("cuda", 0), {_DECODE: CaptureCost(_GIB, 2 * _GIB, 0, 2)})

    def dead_context(spec, forwards, *, warm=False, checked=0):
        raise RuntimeError("CUDA error: unknown error")

    runner._warmed = dead_context
    engine = make_engine(_device=torch.device("cuda", 0), _submodules={"Thinker": _NO_PRECISION})

    with pytest.raises(RuntimeError, match="slot=1 eagerly to size its capture, with 51200 MiB free before it: CUDA"):
        engine._plan_captures({"Thinker": runner}, {"Thinker": {}})


def test_every_bucket_is_sized_whatever_the_pools_size(measured, monkeypatch):
    """Qwen3.5-0.8B with a 64-page KV pool (#728): sizing admitted each
    capture for real pages, the 8,192-token buckets did not fit, and the boot
    failed. A served prompt still pads into them, so each has to be sized for
    the floor and captured. Through the real warm-up, on a real 8-page pool."""
    from mstar.engine.accelerator_graph_config import decode_rows_then_prompt
    from mstar.engine.resources import Segment
    from mstar.engine.resources.kv import manager as manager_mod
    from mstar.engine.resources.kv.config import KVStep, PagedKVConfig
    from mstar.engine.resources.kv.manager import KVManager

    monkeypatch.setattr(manager_mod, "KVTransferManager", lambda *args, **kwargs: None)
    kv = KVManager(
        cfg=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=512, max_num_pages=8, page_size=4),
        name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    kv._cg_max_seq_len = 40
    free = kv._arena.num_free
    # 3 pages, and 13: more than the pool's 7
    fits, wide = _bucket("mixed", 2, 8), _bucket("mixed", 4, 40)

    def declare_step(graph_walk, request_ids, inputs, slot_lease, per_request_info):
        spans = decode_rows_then_prompt(slot_lease.bucket.num_tokens, len(request_ids))
        return SubmoduleStep(
            segments=[], steps={"kv": KVStep(segments=tuple(
                Segment(rid, "main", span) for rid, span in zip(request_ids, spans, strict=True)
            ))},
        )

    opened = set()

    def ensure(key, bs):
        rids = list(range(-bs, 0))
        for rid in rids:
            if rid not in opened:  # each padding row once, as DummyRowPool keeps its rows
                opened.add(rid)
                kv.ingest_capture_row(rid)
        return rids

    runner = _StubMeasuredRunner(torch.device("cuda", 0), {wide: _cost(100), fits: _cost(10)})
    runner.NUM_WARMUP = 0
    runner._dummy_rows = SimpleNamespace(ensure=ensure, reset=lambda rids, free=False: None)
    runner._submodule = SimpleNamespace(declare_step=declare_step, preprocess=lambda **kwargs: {})
    runner._step_runner = SimpleNamespace(
        admit=lambda step: kv.admit(step.get("kv"), step.ctx),
        plan=lambda step: kv.plan(step.get("kv"), step.ctx),
    )
    engine = make_engine(_device=torch.device("cuda", 0), _submodules={"LLM": _NO_PRECISION})

    plan = engine._plan_captures({"LLM": runner}, {"LLM": {}})

    assert set(runner._capture_costs) == {wide, fits}, "every bucket must be sized, so the floor covers it"
    assert plan.buckets["LLM"] == {wide, fits}, "a bucket a served step pads into must be captured"
    assert kv._arena.num_free == free, "sizing must leave every page free"


def test_a_cpu_device_never_asks_the_driver(monkeypatch):
    """Asking the CUDA driver for memory fails an XPU or CPU worker at start. A
    CPU device skips the plan even on a host where CUDA exists."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    driver_calls = []
    for name in ("mem_get_info", "empty_cache", "graph_pool_handle", "memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *args, name=name, **kwargs: driver_calls.append(name))
    runner = _StubMeasuredRunner(torch.device("cpu"), {_DECODE: CaptureCost(_GIB, 2 * _GIB, 0, 2)})
    engine = make_engine(_submodules={"Thinker": None})

    plan = engine._plan_captures({"Thinker": runner}, {"Thinker": {}})

    assert plan is None
    assert driver_calls == [], "a CPU worker must not ask the CUDA driver for memory"


def _succeeds(x: torch.Tensor) -> torch.Tensor:
    return x @ x


def _runs_out_of_memory(x: torch.Tensor) -> torch.Tensor:
    x @ x
    return torch.empty(2 * torch.cuda.mem_get_info(x.device)[0], dtype=torch.uint8, device=x.device)


def _fails_in_capture_end(x: torch.Tensor) -> torch.Tensor:
    """A side stream never joined back: the capture runs, and capture_end refuses it."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        return x @ x


@requires_cuda
@pytest.mark.parametrize("forward", [_succeeds, _runs_out_of_memory, _fails_in_capture_end])
def test_a_throwaway_capture_frees_its_memory_pass_or_fail(forward, monkeypatch):
    """torch releases a graph's pool only for a capture that ended. One that
    failed in capture_end kept its pool, and the cuBLAS workspace the capture
    stream took in it, for good: memory every later bucket was sized without.
    The eager stream keeps its workspace, which every eager step holds."""
    # a captured log record would keep the failed capture's frames, and its memory, alive
    monkeypatch.setattr(accelerator_graph_runner.logger, "disabled", True)
    device = torch.device("cuda")
    x = torch.randn(2048, 2048, device=device)
    # warmed up, as before any capture: cuBLAS can't make its handle inside one
    _succeeds(x)
    # start as a throwaway capture leaves it: the eager stream's workspace made again, no other stream's
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.current_blas_handle()
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(device)

    taken = accelerator_graph_runner._capture_thrown_away(
        partial(accelerator_graph_runner.capture_into_graph, lambda: forward(x), device=device, autocast_dtype=None),
        forward.__name__, ExecutableMemory(),
    )

    assert (taken is None) == (forward is not _succeeds)
    assert torch.cuda.memory_reserved(device) == reserved, "a throwaway capture must hand back all it took"


@requires_cuda
@pytest.mark.gpu_exclusive
def test_graphs_take_no_more_executable_memory_than_sizing_counts():
    """A graph's executable memory is outside the allocator, so no pool shows
    it. On Qwen3-Omni, 162 graphs held 724 MiB beyond their pools, and capture
    ended with less free memory than the largest eager step. The plan credits
    a walk's graphs with what its copies held, so once the copies are released
    the graphs must reuse at least that."""
    device = torch.device("cuda")
    x = torch.zeros(8, device=device)

    def many_kernels():
        y = x
        for _ in range(4096):
            y = y + 1
        return y

    many_kernels()
    capture = partial(accelerator_graph_runner.capture_into_graph, many_kernels, device=device, autocast_dtype=None)
    measured = ExecutableMemory()
    memory = accelerator_graph_runner._capture_thrown_away(capture, "4096 adds", measured)
    pool = AcceleratorGraphPool(torch.cuda.graph_pool_handle())
    torch.cuda.empty_cache()
    free, reserved = torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved()

    # captured while the copies are held, so the graphs can't reuse their memory
    graphs = [capture(pool=pool) for _ in range(8)]
    executable = free - torch.cuda.mem_get_info()[0] - (torch.cuda.memory_reserved() - reserved)
    # captured again after the copies are released, as a runner captures
    measured.release()
    free, reserved = torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved()
    graphs += [capture(pool=pool) for _ in range(8)]
    fresh = free - torch.cuda.mem_get_info()[0] - (torch.cuda.memory_reserved() - reserved)
    del graphs

    assert 0.75 * 8 * memory.outside <= executable <= 8 * memory.outside, (
        f"8 graphs took {executable / _MIB:.0f} MiB outside their pool, sizing counted {8 * memory.outside / _MIB:.0f}"
    )
    assert 0 < measured.held and fresh <= 8 * memory.outside - measured.held, (
        f"8 graphs took {fresh / _MIB:.0f} MiB of new memory, the plan expected "
        f"{(8 * memory.outside - measured.held) / _MIB:.0f}"
    )


_PIECE = 2 * _MIB
_COPY = 5300 * 2**10


class _StubDriver:
    """libcuda and free memory for copies of one graph: each copy takes
    ``per_copy`` bytes, first from what is left of the last piece the driver
    mapped, then from free memory in 2 MiB pieces. ``neighbor`` maps a copy
    to what another process takes from free memory while it is made."""

    def __init__(self, neighbor: dict[int, int], fails_at: int | None = None, per_copy: int = _COPY):
        self.per_copy = per_copy
        self.free = 40 * _GIB
        self.left = 3 * _MIB
        self.neighbor = neighbor
        self.fails_at = fails_at
        self.copies = 0
        self.destroyed = 0

    def cuGraphInstantiateWithFlags(self, copy, graph, flags):
        if self.copies + 1 == self.fails_at:
            return 2  # CUDA_ERROR_OUT_OF_MEMORY
        self.copies += 1
        pieces = max(-(-(self.per_copy - self.left) // _PIECE), 0)
        self.left += pieces * _PIECE - self.per_copy
        self.free -= pieces * _PIECE + self.neighbor.get(self.copies, 0)
        return 0

    def cuGraphExecDestroy(self, copy):
        self.destroyed += 1
        return 0


def _measured(monkeypatch, driver: _StubDriver) -> ExecutableMemory:
    """An ``ExecutableMemory`` measured on one-node copies through ``driver``."""
    monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (driver.free, 80 * _GIB))
    executable = ExecutableMemory()
    executable.measure(SimpleNamespace(raw_cuda_graph=lambda: 1), nodes=1)
    return executable


@pytest.mark.parametrize(
    "neighbor", [{}, {8: -512 * _MIB}, {8: _GIB}], ids=["alone", "a_neighbor_frees", "a_neighbor_allocates"],
)
def test_a_graphs_executable_memory_is_measured_in_whole_pieces(monkeypatch, neighbor):
    """The first copies of a graph fill a piece the driver mapped before, so
    free memory drops by less than those copies take. And free memory is the
    device's: a worker freeing memory on the same GPU while a copy is made
    would make graphs look cheaper than they are, and a worker allocating
    would make them look costlier."""
    driver = _StubDriver(neighbor)

    executable = _measured(monkeypatch, driver)

    per_copy = executable.per_node
    assert _COPY <= per_copy <= _COPY + _PIECE, f"measured {per_copy / _MIB:.2f} MiB a copy, not {_COPY / _MIB:.2f}"
    assert 0 < executable.held <= driver.copies * _COPY, "the plan must not credit more than the copies hold"


def test_a_graph_too_small_to_need_a_piece_is_counted_at_most_one(monkeypatch):
    """512 copies of a graph of a few nodes fit in the piece the driver mapped
    before. Left unmeasured, the graph would never be captured."""
    driver = _StubDriver({}, per_copy=2 * 2**10)

    executable = _measured(monkeypatch, driver)

    assert executable.per_node >= 2 * 2**10, "a graph that fits in a piece must not be counted short"


def test_a_walks_copies_are_held_until_its_runner_captures(monkeypatch):
    """The driver keeps a destroyed graph's executable memory and maps new
    memory beside it. On an H100, a graph measured after an earlier graph's
    copies were destroyed read a third of its cost."""
    driver = _StubDriver({})
    runner = _StubPlannedRunner([_DECODE], peer=[True])
    runner._executables = {("thinker_decode", None): _measured(monkeypatch, driver)}
    assert driver.copies > 0 and driver.destroyed == 0, "the copies must be held while other walks are measured"

    runner.warmup_and_capture({_DECODE})

    assert driver.destroyed == driver.copies, "a runner that captures must hand its copies' memory to its graphs"


def _measured_walk(held: int) -> ExecutableMemory:
    executable = ExecutableMemory()
    executable.held = held
    return executable


def test_a_walks_graphs_reuse_the_memory_its_copies_held():
    """The driver keeps the memory a walk's measured copies held for graphs,
    and free memory doesn't rise when the copies are released. Counted again
    with each graph, that memory left colocated Qwen3-Omni with 1 GiB of
    ballast no room for any graph. Graphs of another walk reuse only part of
    that memory: on an H100, 4096-add graphs took back 12.6 of the 18 MiB that
    621-add copies held."""
    talker = _measured_walk(16 * _MIB)
    pools = {
        # each graph adds 8 MiB of executable memory, and the first its 4 MiB of scratch
        "Talker": {bs: CaptureCost(0, 4 * _MIB, 0, 1, 8 * _MIB, talker) for bs in range(6)},
        "Thinker": {0: CaptureCost(0, 2 * _MIB, 0, 1, 8 * _MIB)},
    }

    plan = plan_captures(pools, free=20 * _MIB)

    assert plan.buckets == {"Talker": {0, 1, 2, 3}, "Thinker": set()}, (
        "the Talker's copies must pay for two Talker graphs' executable memory, once, and none of the Thinker's"
    )


@pytest.mark.parametrize(
    ("fraction", "reserved", "planned"), [(None, 30, 5), (0.45, 30, 2), (0.45, 26, 5)],
    ids=["uncapped", "the_cap_binds", "free_memory_binds"],
)
def test_a_capped_worker_reuses_the_copies_only_within_its_cap(monkeypatch, fraction, reserved, planned):
    """The cap counts a worker's PyTorch memory and its graphs' executable
    memory, but not the copies. Where the cap binds, the copies' memory would
    be room beyond the cap."""
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (8 * _GIB, 80 * _GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: reserved * _GIB)
    talker = _measured_walk(2 * _GIB)
    # a 2 GiB eager step, and graphs of 1 GiB in their pool and 512 MiB outside it
    costs = {bs: CaptureCost(2 * _GIB, _GIB, _GIB, 1, _GIB // 2, talker) for bs in range(8)}
    runner = SimpleNamespace(size_captures=lambda: costs, size_lent_captures=lambda wanted: costs)
    engine = make_engine(
        _device=torch.device("cuda", 0), _submodules={"Talker": _NO_PRECISION}, _gpu_memory_fraction=fraction,
    )

    plan = engine._plan_captures({"Talker": runner}, {"Talker": {}})

    assert len(plan.buckets["Talker"]) == planned, "the graphs must fit in free memory and under the cap"


def test_a_measurement_that_runs_out_of_memory_keeps_what_it_counted(monkeypatch):
    """A crowded GPU can fail a copy's instantiation. Sizing continues with
    the copies made before the failure."""
    driver = _StubDriver({}, fails_at=4)

    executable = _measured(monkeypatch, driver)
    executable.release()

    assert executable.per_node >= _COPY, "the copies made before the failure must not be counted short"
    assert driver.destroyed == driver.copies == 3, "every copy the measurement made must be destroyed"


def test_a_graph_whose_executable_memory_cannot_be_measured_is_left_unsized(monkeypatch):
    """Every copy can fail to instantiate on a crowded GPU. Counted as zero,
    the graph's executable memory would go unplanned."""
    monkeypatch.setattr(accelerator_graph_runner, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *args, **kwargs: [])
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None, raising=False)
    monkeypatch.setattr(accelerator_graph_runner, "_graph_nodes", lambda graph: 1400)
    monkeypatch.setattr(ExecutableMemory, "measure", lambda self, graph, nodes: None)

    memory = accelerator_graph_runner._capture_thrown_away(
        lambda pool, keep_graph: (object(), {}), "decode", ExecutableMemory(),
    )

    assert memory is None, "a graph whose executable memory went unmeasured must not be planned"


class _Blas:
    """torch's BLAS workspaces, as a throwaway capture reaches them: ``held``
    names those made, the current stream's cuBLAS and Lt ones, another
    stream's (``side``), and those a capture made in its pool (``pool``),
    which hold it after the graph goes before torch 2.12; and a tensor made in
    the capture and kept past it (``state``), which no clear frees. On CUDA
    before torch 2.12 (``blas`` "cuda" or "unified") the Lt GEMM makes the
    stream's cuBLAS workspace too, and one of its own unless torch unifies
    them; on ROCm, and on CUDA from 2.12 without unification ("apart"), only
    its own. Where ``full``, there is no room to make a workspace not held."""

    SIZES = {"cublas": 32 * _MIB, "lt": _MIB, "side": 32 * _MIB, "pool": 33 * _MIB, "state": 2 * _MIB}

    def __init__(self, monkeypatch, held: Collection[str], blas: str = "cuda", full: bool = False):
        self.held, self.blas, self.full = set(held), blas, full
        monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 1))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: self.allocated())
        monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *args, **kwargs: [{
            "segment_pool_id": (0, 1), "total_size": self.SIZES["pool"] + self.SIZES["state"],
            "allocated_size": self.allocated("pool", "state"),
        }])
        monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", self.clear, raising=False)
        monkeypatch.setattr(torch.cuda, "current_blas_handle", lambda: self.make("cublas"))
        monkeypatch.setattr(accelerator_graph_runner, "_LtWorkspace", lambda device: SimpleNamespace(make=self.lt))
        monkeypatch.setattr(accelerator_graph_runner, "_graph_nodes", lambda graph: 0)

    def allocated(self, *names: str) -> int:
        return sum(size for name, size in self.SIZES.items() if name in self.held and (not names or name in names))

    def clear(self) -> None:
        self.held &= {"state"}

    def make(self, workspace: str) -> None:
        if self.full and workspace not in self.held:
            raise torch.OutOfMemoryError(f"no room for {workspace}'s workspace")
        self.held.add(workspace)

    def lt(self) -> None:
        if self.blas != "apart":
            self.make("cublas")
        if self.blas != "unified":
            self.make("lt")

    def throw_away(self, kept: bool, state: bool = False) -> GraphMemory | None:
        """A throwaway capture whose workspaces stay in its pool where ``kept``,
        and which leaves a tensor made in it past it where ``state``."""

        def capture(pool, keep_graph):
            if kept:
                self.held.add("pool")
            if state:
                self.held.add("state")
            return object(), {}

        measured = ExecutableMemory()
        measured.per_node = 0.0
        return accelerator_graph_runner._capture_thrown_away(capture, "decode", measured)


@pytest.mark.parametrize(
    ("held", "blas"),
    [
        ({"cublas", "lt"}, "cuda"), ({"cublas"}, "unified"), ({"cublas"}, "cuda"), ((), "cuda"), ((), "unified"),
        ({"lt"}, "apart"), ({"cublas", "lt"}, "apart"), ({"cublas"}, "apart"), ((), "apart"),
    ],
    ids=[
        "cublas_and_lt", "unified_lt", "cublas_alone", "no_gemm", "no_gemm_unified_lt",
        "apart_lt_alone", "apart_both", "apart_cublas_alone", "apart_no_gemm",
    ],
)
def test_a_throwaway_capture_leaves_the_eager_streams_workspaces_as_they_were(monkeypatch, caplog, held, blas):
    """Before torch 2.12 the workspaces a capture makes on its stream hold its
    pool after the graph goes, and torch clears them only with every other.
    The eager stream's, cuBLAS's (32 MiB on H200) and Lt's where it keeps its
    own (76 MiB for hipBLASLt), left cleared by the last throwaway capture
    before the plan reads free memory (`size_lent_captures`' come right before
    it), read as free to the plan, and the first eager step after capture took
    them past the floor. Made where no step used them, they would hold memory
    no step needs. With nothing else lost, the boot log says nothing."""
    blas = _Blas(monkeypatch, held, blas)
    before = blas.allocated()

    with caplog.at_level("WARNING", logger=accelerator_graph_runner.logger.name):
        blas.throw_away(kept=True)

    assert blas.held == set(held), "the eager stream must keep the workspaces it held, and only those"
    assert blas.allocated() == before
    assert not caplog.records


def test_a_throwaway_capture_whose_graph_took_its_workspaces_clears_none(monkeypatch):
    """torch 2.12 frees a capture's workspaces with its graph, so the pool holds
    nothing to clear, and every stream keeps its own."""
    blas = _Blas(monkeypatch, {"cublas", "lt", "side"})

    blas.throw_away(kept=False)

    assert blas.held == {"cublas", "lt", "side"}


def test_a_throwaway_capture_says_what_it_cleared_of_other_streams(monkeypatch, caplog):
    """Clearing the pool's workspaces clears every stream's: one that is not
    this thread's current stream can't be told apart to be made again, so
    the boot log says how much its steps will make after the plan."""
    blas = _Blas(monkeypatch, {"cublas", "side"})

    with caplog.at_level("WARNING", logger=accelerator_graph_runner.logger.name):
        blas.throw_away(kept=True)

    assert blas.held == {"cublas"}
    assert "freed 32 MiB more" in caplog.text


def test_a_throwaway_capture_says_what_outlived_it_in_its_pool(monkeypatch, caplog):
    """A tensor made in a capture and kept past it (Qwen3.5's rope cache held
    a step's cos and sin into the next) holds the pool, which no clear frees.
    Counted as a workspace, it came off what the clear freed of other streams."""
    blas = _Blas(monkeypatch, {"cublas", "side"})

    with caplog.at_level("WARNING", logger=accelerator_graph_runner.logger.name):
        blas.throw_away(kept=True, state=True)

    assert blas.held == {"cublas", "state"}
    assert "freed 32 MiB more" in caplog.text
    assert "2.00 MiB of its throwaway capture's pool outlived the graph" in caplog.text
    assert "holds the pool's 35 MiB of segments" in caplog.text, "its segments can't be released while it lives"


def test_a_throwaway_capture_with_no_room_to_probe_clears_every_workspace(monkeypatch, caplog):
    """Telling which workspaces the eager stream held makes those it lacked.
    Where one doesn't fit, the out-of-memory error escaped sizing on that rank
    alone: its boot failed there, as a step that could not run, while the
    other ranks waited on its next collective. Cleared instead, the stream's
    steps make their workspaces again."""
    blas = _Blas(monkeypatch, {"lt", "side"}, full=True)

    with caplog.at_level("WARNING", logger=accelerator_graph_runner.logger.name):
        blas.throw_away(kept=True)

    assert blas.held == set()
    assert "no room to tell which BLAS workspaces" in caplog.text
    assert "more, of other streams'" not in caplog.text, "the eager stream's own went too, so it can't say"


def test_making_the_lt_workspace_puts_the_blas_backend_back(monkeypatch):
    """`_LtWorkspace` runs its GEMM on the Lt backend: left there, every GEMM
    of the process after it would run on cuBLASLt (hipBLASLt)."""
    backend, ran = ["cublas"], []

    def preferred_blas_library(library=None):
        if library is not None:
            backend[0] = library
        return backend[0]

    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", preferred_blas_library)
    monkeypatch.setattr(torch, "mm", lambda *args, **kwargs: ran.append(backend[0]))
    lt = object.__new__(accelerator_graph_runner._LtWorkspace)
    lt._a = lt._out = None

    lt.make()

    assert (ran, backend) == (["cublaslt"], ["cublas"])


_WORKSPACES = """
import logging
import sys
from functools import partial

import torch

from mstar.engine import accelerator_graph_runner as runner

logging.basicConfig(level=logging.WARNING)
device = torch.device("cuda")
x = torch.randn(256, 256, device=device)


def without_room(clear, what):
    # under 32 MiB left on the device as the probes run: no room for cuBLAS's workspace
    torch.cuda.empty_cache()
    held, chunk = [], torch.cuda.mem_get_info()[0]
    while torch.cuda.mem_get_info()[0] > 24 << 20 and chunk >= 2 << 20:
        chunk = min(chunk, torch.cuda.mem_get_info()[0] - (16 << 20))
        try:
            held.append(torch.empty(chunk, dtype=torch.uint8, device=device))
        except torch.OutOfMemoryError:
            chunk //= 2
    print("free as the probes ran:", torch.cuda.mem_get_info()[0], file=sys.stderr)
    try:
        return clear(what)
    finally:
        del held


if sys.argv[3:] == ["full"]:
    runner._clear_blas_workspaces = partial(without_room, runner._clear_blas_workspaces)


def lt_and_cublas():
    torch.backends.cuda.preferred_blas_library("cublaslt")
    y = x @ x
    torch.backends.cuda.preferred_blas_library("cublas")
    return y @ x


def never_ended():
    # a side stream never joined back: the capture runs, and capture_end refuses it, so its pool stays
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        return lt_and_cublas()


# the thread's cuBLAS handle, made outside any capture, which can't make it
side = torch.cuda.Stream()
with torch.cuda.stream(side):
    torch.cuda.current_blas_handle()
torch._C._cuda_clearCublasWorkspaces()
step = lt_and_cublas if sys.argv[1] == "gemms" else (lambda: x + x)
step()
torch.cuda.synchronize()
before = torch.cuda.memory_allocated()
measured = runner.ExecutableMemory()
measured.per_node = 0.0
ended = sys.argv[2] == "ended"
capture = partial(
    runner.capture_into_graph, lt_and_cublas if ended else never_ended, device=device, autocast_dtype=None,
)
assert (runner._capture_thrown_away(capture, "gemms", measured) is None) != ended
planned = torch.cuda.memory_allocated()
step()
torch.cuda.synchronize()
print(before, planned, torch.cuda.memory_allocated())
"""


@requires_cuda
@pytest.mark.parametrize("unified", ["0", "1"], ids=["own_lt", "unified_lt"])
@pytest.mark.parametrize("capture", ["ended", "never_ended"])
@pytest.mark.parametrize("step", ["gemms", "adds"])
def test_a_throwaway_capture_leaves_the_eager_streams_workspaces_on_a_gpu(step, capture, unified):
    """`test_a_throwaway_capture_leaves_the_eager_streams_workspaces_as_they_were`
    on the GPU, where an Lt workspace is the stream's own (3 MiB here, against
    cuBLAS's 32) or cuBLAS's (``unified``, torch 2.12's default): after the
    capture, as the plan reads free memory, the eager stream holds what its
    steps held before, so the next one allocates no workspace; a stream whose
    steps ran no GEMM holds none. A capture that never ended keeps its pool,
    and its workspaces in it, under any torch."""
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ, "PYTHONPATH": str(root), "TORCH_CUBLASLT_UNIFIED_WORKSPACE": unified,
        "CUBLASLT_WORKSPACE_SIZE": "3072",
    }
    out = subprocess.run(
        [sys.executable, "-c", _WORKSPACES, step, capture], cwd=root, env=env, capture_output=True, text=True,
        timeout=300, check=False,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    before, planned, after = map(int, out.stdout.split()[-3:])

    assert planned == before, f"the capture left {(planned - before) / _MIB:+.1f} MiB of the eager stream's workspaces"
    assert after == planned, f"the next eager step made {(after - planned) / _MIB:.1f} MiB of workspace after the plan"


@requires_cuda
@pytest.mark.gpu_exclusive
def test_a_throwaway_capture_with_no_room_to_probe_warns_on_a_gpu():
    """`test_a_throwaway_capture_with_no_room_to_probe_clears_every_workspace`
    on the GPU: with under 32 MiB free as the probes run, a stream whose steps
    ran no GEMM has no room for the cuBLAS workspace that would tell it held
    none. Sizing warns and clears every workspace, rather than raise the
    out-of-memory error on one rank. The capture never ends, so its pool
    keeps its workspaces under any torch."""
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        [sys.executable, "-c", _WORKSPACES, "adds", "never_ended", "full"], cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True, timeout=300, check=False,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert "no room to tell which BLAS workspaces" in out.stderr
    before, planned, after = map(int, out.stdout.split()[-3:])

    assert planned == before, f"the capture left {(planned - before) / _MIB:+.1f} MiB of workspaces"
    assert after == planned, f"the next eager step made {(after - planned) / _MIB:.1f} MiB after the plan"


@requires_cuda
def test_a_checked_peak_counts_no_free_another_stream_left_pending():
    """A block freed after use on another stream leaves ``allocated_bytes`` at
    once, but ``requested_bytes`` only when the allocator next checks its
    events, at an allocation. Read into a checked forward's baseline, it came
    off that forward's peak: 18 MiB requested read as 14."""
    device = torch.device("cuda")
    side = torch.cuda.Stream()
    pending = torch.empty(4 * _MIB, dtype=torch.uint8, device=device)
    pending.record_stream(side)
    del pending
    torch.cuda.synchronize()

    _, peak = accelerator_graph_runner._peak_of(
        lambda: torch.empty(18 * _MIB, dtype=torch.uint8, device=device), device, requested=True,
    )

    assert peak.requested >= 18 * _MIB, f"an 18 MiB forward requested {peak.requested / _MIB:.0f} MiB at its peak"


def test_a_throwaway_capture_reads_its_pool_as_the_installed_torch_takes_it(monkeypatch):
    """`memory_snapshot` takes ``include_traces`` only from torch 2.11, and
    pyproject allows 2.9. On 2.9 and 2.10 the call raised TypeError while
    sizing, so no graph was captured and the server ran eager."""
    signature = inspect.signature(torch.cuda.memory_snapshot)
    calls = []
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda *args, **kwargs: calls.append((args, kwargs)) or [])
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None, raising=False)
    monkeypatch.setattr(accelerator_graph_runner, "_graph_nodes", lambda graph: 0)
    measured = ExecutableMemory()
    measured.per_node = 0.0

    accelerator_graph_runner._capture_thrown_away(lambda pool, keep_graph: (object(), {}), "decode", measured)

    assert calls, "the pool is read off the snapshot"
    for args, kwargs in calls:
        try:
            signature.bind(*args, **kwargs)
        except TypeError as error:
            pytest.fail(f"torch {torch.__version__} refuses the snapshot call, so every capture would fail: {error}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the reference is dropped in torch's CUDA snapshot")
def test_sizing_a_throwaway_capture_keeps_the_references_to_its_pool_id(monkeypatch):
    """Sizing leaves the id's references as they were: past 256 pools the id is no cached
    small int, so a dropped reference frees it while the pool's handle still holds it."""
    pool_id = (0, int("1000007"))
    held = [pool_id[1]] * 4  # so the id outlives a dropped reference and the count stays readable
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: pool_id)
    monkeypatch.setattr(accelerator_graph_runner, "_graph_nodes", lambda graph: 0)
    measured = ExecutableMemory()
    measured.per_node = 0.0
    before = sys.getrefcount(pool_id[1])

    memory = accelerator_graph_runner._capture_thrown_away(
        lambda pool, keep_graph: (object(), {}), "decode", measured,
    )
    # read as `before` was: inside the assert, pytest's rewrite holds one more reference
    after = sys.getrefcount(pool_id[1])

    assert memory is not None
    assert after == before, "sizing the capture dropped a reference to its pool id"
    del held


def _cost(graph: int, kept: int = 0, peak: int = 0, slots: int = 1) -> CaptureCost:
    """A bucket's cost, in MiB."""
    return CaptureCost(peak=peak * _MIB, graph=graph * _MIB, kept=kept * _MIB, slots=slots)


def test_the_plan_takes_small_graphs_from_every_pool_first():
    """700 MiB beside a 1 GiB eager step: largest first, Code2Wav's bs=32 and
    bs=1 would take it all and leave the Talker none."""
    pools = {
        "Code2Wav": {"bs=32": _cost(600), "bs=1": _cost(100)},
        "Talker": {"bs=32": _cost(500, peak=1024), "bs=1": _cost(100)},
    }

    plan = plan_captures(pools, free=(1024 + 700) * _MIB)

    assert plan.floor == 1024 * _MIB, "the floor is the largest eager step in any pool"
    assert plan.buckets == {"Code2Wav": {"bs=1"}, "Talker": {"bs=1", "bs=32"}}, (
        "every pool's cheapest graphs must come before any pool's biggest"
    )


def test_a_graphs_executable_memory_counts_against_the_floor():
    """Planned by their pools alone, colocated Qwen3-Omni's graphs left free
    memory 241 MiB short of its largest eager step, because each graph's
    executable memory is outside the allocator."""
    costs = {bs: _cost(100, kept=100, peak=1024)._replace(outside=50 * _MIB) for bs in (1, 2)}

    plan = plan_captures({"Thinker": costs}, free=(1024 + 250) * _MIB)

    assert len(plan.buckets["Thinker"]) == 1, "both pools fit in 250 MiB, but not with their graphs' 100 MiB outside"
    assert (plan.predicted["Thinker"], plan.outside["Thinker"]) == (100 * _MIB, 50 * _MIB)


def test_a_bucket_goes_in_with_all_its_slots_or_not_at_all():
    """Two slots of a 200 MiB graph that keeps 100 MiB of outputs take 300 MiB:
    the second slot reuses the first's scratch but not its outputs."""
    pools = {"Thinker": {"decode": _cost(200, kept=100, slots=2)}}

    assert plan_captures(pools, free=250 * _MIB).buckets == {"Thinker": set()}, "room for one slot is room for none"
    assert plan_captures(pools, free=300 * _MIB).predicted == {"Thinker": 300 * _MIB}


def test_a_graph_keeps_its_outputs_in_whole_segments():
    """Code2Wav's bs=2 graph keeps 373 KB of outputs. Captured after bs=8 into
    one pool, it took a fresh 2 MiB segment: bs=8's scratch had no small block
    left for it, and the pool came out over the plan."""
    bs2 = CaptureCost(peak=0, graph=390 * _MIB, kept=381780, slots=1)
    pools = {"Code2Wav": {"bs=8": _cost(1552, kept=2), "bs=2": bs2}}

    plan = plan_captures(pools, free=2 * _GIB)

    assert plan.predicted == {"Code2Wav": (1550 + 2 + 2) * _MIB}, "a small tensor must count as the segment it may need"


def test_the_same_costs_give_the_same_plan_in_any_order():
    """Nodes came from a set, so the order a plan sees its pools in changed
    from boot to boot. A tie goes to the node named first."""
    talker, code2wav = {"bs=1": _cost(100)}, {"bs=1": _cost(100)}

    one = plan_captures({"Talker": talker, "Code2Wav": code2wav}, free=150 * _MIB)
    other = plan_captures({"Code2Wav": code2wav, "Talker": talker}, free=150 * _MIB)

    assert one.buckets == other.buckets == {"Code2Wav": {"bs=1"}, "Talker": set()}, (
        "the plan must not depend on the order the pools come in"
    )


class _PeerGroup:
    """One of two ranks, whose peer's flags are ``peer``: an agree on fewer
    values than that reads the first of them."""

    world_size = 2

    def __init__(self, peer: list[bool]):
        self._peer = peer

    def barrier(self):
        pass

    def agree(self, values, op):
        pick = min if op == ReduceOp.MIN else max
        return [int(pick(a, b)) for a, b in zip(values, self._peer[:len(values)], strict=True)]


class _StubPlannedRunner:
    """The real capture loop over stub captures, one slot per bucket, on a rank whose peer planned ``peer``."""

    warmup_and_capture = AcceleratorGraphRunner.warmup_and_capture
    _buckets_captured_everywhere = AcceleratorGraphRunner._buckets_captured_everywhere
    _register_slot = AcceleratorGraphRunner._register_slot
    _report_dropped = AcceleratorGraphRunner._report_dropped
    NUM_WARMUP = AcceleratorGraphRunner.NUM_WARMUP

    def __init__(self, buckets: list[BucketKey], peer: list[bool]):
        self._specs = [CGSlotSpec(bucket=bucket, slot=0, config=SimpleNamespace()) for bucket in buckets]
        self._capture_costs = {bucket: _cost(100) for bucket in buckets}
        self._device = torch.device("cpu")
        self._submodule_name = "Thinker"
        self._resident = None
        self._num_slots = 1
        self._buckets = {}
        peer_group = _PeerGroup(peer)
        self._comm_group = JointGroups(tp_group=peer_group, sp_group=CommGroup.trivial(), instance=peer_group)
        self._dummy_rows = SimpleNamespace(release_all=lambda: None)
        self._graph_backend = SimpleNamespace(
            is_available=lambda: True, graph_pool_handle=lambda: AcceleratorGraphPool(object()),
            memory_allocated=lambda: 0,
        )
        self._blocked_buckets = []
        self._executables = {}
        self._twins = {}
        self._resources = {"sampler": SimpleNamespace(lean_capture=True), "lora": SimpleNamespace(lean_capture=True)}
        self.dropped_buckets = []
        self.tried: list[BucketKey] = []
        self.forwards: list[int] = []
        # buckets whose capture raises
        self.failing: set[BucketKey] = set()

    def prepare_for_capture(self):
        return self._specs

    def _capture_one(self, spec, forwards):
        self.tried.append(spec.bucket)
        self.forwards.append(forwards)
        if spec.bucket in self.failing:
            raise RuntimeError("out of memory")
        return spec.bucket

    _get_addtl_slot_specs = staticmethod(lambda spec: [])
    _log_memory = staticmethod(lambda before, after: None)


def test_a_tp_runner_captures_only_what_every_rank_planned():
    """Each rank plans on its own device. A bucket only this rank planned would
    be replayed here while the peer runs it eager, and a collective inside it
    would hang."""
    runner = _StubPlannedRunner([_DECODE, _PREFILL], peer=[True, False])

    runner.warmup_and_capture({_DECODE, _PREFILL})

    assert runner.tried == [_DECODE], "a bucket the peer did not plan must not be captured here"


def test_a_runner_captures_its_costliest_bucket_first():
    """The Codec's buckets come in batch-size order, its smallest window first
    at each size. Captured that way, every larger window outgrew what the last
    had left, and the pool took 11222 MiB against 9068 predicted."""
    runner = _StubPlannedRunner([_DECODE, _PREFILL], peer=[True, True])
    runner._capture_costs = {_DECODE: _cost(100), _PREFILL: _cost(900)}

    runner.warmup_and_capture({_DECODE, _PREFILL})

    assert runner.tried == [_PREFILL, _DECODE], "the costliest graph must go first, so the rest reuse its pool"


@pytest.mark.parametrize(
    ("planned", "forwards"), [({_DECODE, _PREFILL}, 0), (None, AcceleratorGraphRunner.NUM_WARMUP)],
    ids=["sized", "no_plan"],
)
def test_capture_warms_a_bucket_up_only_when_sizing_did_not(planned, forwards):
    """Only CUDA plans, and sizing runs each forward a capture needs first. An
    XPU device has no plan, so it captures every bucket and warms each up itself."""
    runner = _StubPlannedRunner([_DECODE, _PREFILL], peer=[True, True])

    runner.warmup_and_capture(planned)

    assert sorted(runner.tried, key=str) == sorted([_DECODE, _PREFILL], key=str)
    assert runner.forwards == [forwards, forwards], "a capture must run the warm-up sizing didn't"


@pytest.mark.parametrize(
    ("fraction", "reserved", "planned"), [(None, 30, 8), (0.45, 30, 4), (0.45, 40, 0)],
    ids=["uncapped", "capped", "over_the_cap"],
)
def test_the_cap_bounds_the_plan(monkeypatch, fraction, reserved, planned):
    """Two workers share GPU 0 in qwen3tts_1p7b_split. Each saw the other's
    memory as used, never as held back, so the first to capture could take the
    other's room. Under 0.45 of 80 GiB, a worker holding 30 GiB has 6 left: the
    2 GiB eager step and four 1 GiB graphs."""
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (50 * _GIB, 80 * _GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: reserved * _GIB)
    # graphs that share no scratch, so each takes its full GiB
    costs = {bs: CaptureCost(peak=2 * _GIB, graph=_GIB, kept=_GIB, slots=1) for bs in range(8)}
    talker = SimpleNamespace(size_captures=lambda: costs, size_lent_captures=lambda wanted: costs)
    engine = make_engine(
        _device=torch.device("cuda", 0), _submodules={"Talker": _NO_PRECISION}, _gpu_memory_fraction=fraction,
    )

    plan = engine._plan_captures({"Talker": talker}, {"Talker": {}})

    assert len(plan.buckets["Talker"]) == planned, "the worker's graphs and eager step must fit under its cap"


def test_a_runner_with_no_graphs_keeps_its_largest_bucket_as_its_batch_cap():
    """A runner that captured nothing runs every bucket eager, and the floor
    covers eager steps only up to its largest bucket."""
    code2wav = make_mgmt(
        SimpleNamespace(max_batch_size=lambda walk: None),
        capture_runner=SimpleNamespace(max_batch_size_for=lambda walk: 32),
    )
    engine = make_engine(_submodules={"Code2Wav": code2wav})

    cap = engine.get_max_batch_size("Code2Wav", "code2wav_chunk")

    assert cap == 32, "a batch past the largest bucket is an eager step the floor never measured"


# ---- lean twins ----

def _twin(bucket: BucketKey, *lean: str) -> BucketKey:
    return BucketKey(bucket.graph_walk, bucket.bs, bucket.num_tokens, bucket.cg_key_info, frozenset(lean))


_DECODE8 = _bucket("thinker_decode", 8, 8)


def test_a_twin_never_takes_a_plain_buckets_room():
    """On a tight card the greedy twins, cheaper than the widest plain bucket, used to
    take its room, and a deployment requiring graphs failed to boot."""
    twin = _twin(_DECODE8, "sampler")
    pools = {"LLM": {_DECODE: _cost(100, kept=100), _DECODE8: _cost(100, kept=100), twin: _cost(60, kept=60)}}

    plan = plan_captures(pools, free=200 * _MIB)

    assert plan.buckets == {"LLM": {_DECODE, _DECODE8}}, "every plain bucket must be planned before any twin"
    assert plan_captures(pools, free=260 * _MIB).buckets == {"LLM": {_DECODE, _DECODE8, twin}}


def test_a_twin_is_planned_only_beside_its_plain_bucket():
    """Its steps are its plain bucket's: without that one they run eagerly, and the twin
    would never be leased."""
    twin = _twin(_DECODE, "sampler")
    pools = {"LLM": {_DECODE: _cost(300, kept=300), twin: _cost(10, kept=10)}}

    assert plan_captures(pools, free=100 * _MIB).buckets == {"LLM": set()}


def test_the_costliest_twins_are_the_first_left_out():
    """Twins go in cheapest first, as plain buckets do; at equal cost the tie goes to
    capture order, which lists the widest first."""
    twins = {_twin(_DECODE8, "sampler"): _cost(30, kept=30), _twin(_DECODE, "sampler"): _cost(60, kept=60)}
    pools = {"LLM": {_DECODE: _cost(10, kept=10), _DECODE8: _cost(10, kept=10), **twins}}

    plan = plan_captures(pools, free=(20 + 50) * _MIB)

    assert plan.buckets == {"LLM": {_DECODE, _DECODE8, _twin(_DECODE8, "sampler")}}
    tied = {"LLM": {_DECODE: _cost(10, kept=10), _DECODE8: _cost(10, kept=10),
                    _twin(_DECODE, "sampler"): _cost(30, kept=30), _twin(_DECODE8, "sampler"): _cost(30, kept=30)}}
    assert plan_captures(tied, free=(20 + 30) * _MIB).buckets == {"LLM": {_DECODE, _DECODE8, _twin(_DECODE, "sampler")}}


def test_a_region_captured_lean_alone_plans_as_a_plain_bucket():
    """A one-row region's bucket names the LoRA pool lean, with no plain twin beside it."""
    region = ("vision", BucketKey("__piecewise__", 1, 64, "vision", frozenset({"lora"})))

    assert plan_captures({"N piecewise": {region: _cost(10)}}, free=100 * _MIB).buckets == {"N piecewise": {region}}


def test_a_runner_captures_every_plain_bucket_before_any_twin():
    twin = _twin(_PREFILL, "sampler")
    runner = _StubPlannedRunner([_DECODE, twin, _PREFILL], peer=[True, True, True])
    runner._capture_costs = {_DECODE: _cost(100), _PREFILL: _cost(900), twin: _cost(800)}

    runner.warmup_and_capture({_DECODE, _PREFILL, twin})

    assert runner.tried == [_PREFILL, _DECODE, twin], "a twin must not take memory a plain bucket would capture into"


def test_a_twin_is_kept_only_while_every_rank_keeps_its_plain_bucket(caplog):
    """The peer left the plain bucket out, so its steps run eagerly on both ranks: a
    twin captured here alone would be leased here alone."""
    twin = _twin(_DECODE, "sampler")
    runner = _StubPlannedRunner([_DECODE, twin], peer=[False, True])

    with caplog.at_level("INFO"):
        runner.warmup_and_capture({_DECODE, twin})

    assert runner.tried == [] and runner._buckets == {}, "the twin must not be planned without its plain bucket"
    assert runner.dropped_buckets == [_DECODE], "the plain bucket runs eagerly, and says so"
    assert "lean twin" not in caplog.text, "its steps don't replay a plain bucket: the plain one's error covers them"


@pytest.mark.parametrize("fewer", [False, True], ids=["plain", "fewer_lean"])
def test_a_twin_left_out_is_not_a_dropped_bucket(caplog, monkeypatch, fewer):
    from mstar.engine.accelerator_graph_runner import fail_if_graphs_required

    both, sampler = _twin(_DECODE, "sampler", "lora"), _twin(_DECODE, "sampler")
    buckets = [_DECODE, both, sampler] if fewer else [_DECODE, both]
    runner = _StubPlannedRunner(buckets, peer=[True] * len(buckets))
    runner.failing = {both}

    with caplog.at_level("INFO"):
        runner.warmup_and_capture(set(buckets))

    assert runner.dropped_buckets == [], "a twin's steps replay another bucket, not eagerly"
    monkeypatch.setenv("MSTAR_REQUIRE_ACCELERATOR_GRAPHS", "1")
    fail_if_graphs_required([str(key) for key in runner.dropped_buckets])
    serving = f"the lean twin {sampler}" if fewer else "the plain bucket"
    line = f"lean twin {both} not captured; its steps replay {serving}"
    assert [(r.levelname, r.getMessage()) for r in caplog.records if "lean twin" in r.getMessage()] == [
        ("INFO", f"AcceleratorGraphRunner[Thinker]: {line}"),
    ]
    assert "these run eagerly" not in caplog.text
    assert both not in runner._buckets and _DECODE in runner._buckets
    assert runner._twins == ({_DECODE: {sampler.lean: sampler}} if fewer else {})
