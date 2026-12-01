"""A first start compiles the capture buckets in the sizing warm-up, minutes
with nothing else in the log. The warm-up says what it is doing and how far it
has got, once a bucket's last slot is warmed up, at most every
``SizingProgress.EVERY_S``; only rank 0 of an instance logs. Both runners
report: the engine's and a piecewise region's."""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest  # noqa: E402
import torch  # noqa: E402
from test_capture_budget import _bucket, _StubMeasuredRunner, measured  # noqa: E402,F401  (sibling helpers)

from mstar.distributed.communication import CommGroup, JointGroups  # noqa: E402
from mstar.engine import accelerator_graph_runner as agr  # noqa: E402
from mstar.engine.accelerator_graph_runner import (  # noqa: E402
    CaptureCost,
    PiecewiseAcceleratorGraphRunner,
    WarmedRegion,
)

_MIB = 2**20


class _TimedRegion:
    """`PiecewiseAcceleratorGraphRunner.size_captures` over stub warm-ups of
    ``shapes``, two slots each; each slot's warm-up takes ``seconds``."""

    size_captures = PiecewiseAcceleratorGraphRunner.size_captures
    _bucket = PiecewiseAcceleratorGraphRunner._bucket
    NUM_WARMUP = PiecewiseAcceleratorGraphRunner.NUM_WARMUP

    def __init__(self, shapes, clock, seconds):
        self._shapes, self._clock, self._seconds = shapes, clock, seconds
        self._label, self._lean, self._num_slots = "vision_blocks", frozenset(), 2
        self._device, self._autocast_dtype, self._node_name = torch.device("cuda", 0), None, "vision_encoder"
        self._graph_backend = SimpleNamespace(set_device=lambda: None)
        self._output_likes, self._capture_costs, self._lent = {}, {}, set()
        self._executable = agr.ExecutableMemory()
        self._dummy_rows = SimpleNamespace(release_all=lambda: None)
        trivial = CommGroup.trivial()
        self._comm_group = JointGroups(tp_group=trivial, sp_group=trivial, instance=trivial)

    def prepare_for_capture(self):
        return self._shapes

    @contextmanager
    def _warmed(self, shape, slot, forwards):
        cost = CaptureCost(_MIB, 2 * _MIB, 0, 2)
        yield WarmedRegion(run=lambda: cost, static_inputs={}, dummy_rids=[], warm_outputs={}, peak=cost.peak)
        self._clock[0] += self._seconds


class _TimedRunner(_StubMeasuredRunner):
    """Each slot's warm-up takes ``seconds`` on the patched clock."""

    def __init__(self, buckets, clock, seconds, rank=0):
        super().__init__(torch.device("cuda", 0), {b: CaptureCost(_MIB, 2 * _MIB, 0, 2) for b in buckets})
        self._clock, self._seconds = clock, seconds
        if rank:
            self._comm_group.instance = SimpleNamespace(rank=rank, world_size=2, barrier=lambda: None)

    @contextmanager
    def _warmed(self, spec, forwards):
        with super()._warmed(spec, forwards) as warmed:
            yield warmed
        self._clock[0] += self._seconds


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(agr.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(agr.SizingProgress, "_announced", False)
    # a region's throwaway capture, which the `measured` fixture sizes, on the CPU
    monkeypatch.setattr(agr, "capture_with_static_outputs", lambda run, warm_outputs, pool, **_: (None, run()))
    return now


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == agr.logger.name]


_BUCKETS = [_bucket("decode", bs, bs) for bs in (4, 2, 1)]
_ANNOUNCE = "Warming up the capture buckets, 3 on Thinker first; on a first start compiling them can take minutes"
pytestmark = pytest.mark.usefixtures("measured")


def test_a_slow_warm_up_logs_when_a_buckets_last_slot_is_done(clock, caplog):
    caplog.set_level(logging.INFO, logger=agr.logger.name)
    _TimedRunner(_BUCKETS, clock, seconds=35).size_captures()
    # two slots a bucket, 35 s each: the buckets are done at 70, 140 and 210 s
    assert _lines(caplog) == [
        _ANNOUNCE,
        "Thinker: 1 of 3 capture buckets warmed up in 70 s (last: decode[bs=4,tokens=4])",
        "Thinker: 2 of 3 capture buckets warmed up in 140 s (last: decode[bs=2,tokens=2])",
        "Thinker: 3 capture buckets warmed up in 210 s",
    ]


def test_only_the_first_runner_announces_and_a_fast_one_stays_quiet(clock, caplog):
    caplog.set_level(logging.INFO, logger=agr.logger.name)
    _TimedRunner(_BUCKETS, clock, seconds=1).size_captures()
    _TimedRunner(_BUCKETS, clock, seconds=1).size_captures()
    assert _lines(caplog) == [_ANNOUNCE]


def test_a_follower_rank_logs_nothing(clock, caplog):
    caplog.set_level(logging.INFO, logger=agr.logger.name)
    _TimedRunner(_BUCKETS, clock, seconds=35, rank=1).size_captures()
    assert _lines(caplog) == []


def test_a_runner_without_buckets_logs_nothing(clock, caplog):
    caplog.set_level(logging.INFO, logger=agr.logger.name)
    _TimedRunner([], clock, seconds=35).size_captures()
    assert _lines(caplog) == []


def test_a_piecewise_region_logs_its_shapes_as_buckets(clock, caplog):
    caplog.set_level(logging.INFO, logger=agr.logger.name)
    shapes = [SimpleNamespace(bs=1, total_tokens=n) for n in (4096, 16384)]
    _TimedRegion(shapes, clock, seconds=20).size_captures()
    # largest first, two slots of 20 s each: the shapes are done at 40 and 80 s
    assert _lines(caplog) == [
        "Warming up the capture buckets, 2 on vision_blocks first; on a first start compiling them can take minutes",
        "vision_blocks: 1 of 2 capture buckets warmed up in 40 s (last: bs=1 total_tokens=16384)",
        "vision_blocks: 2 capture buckets warmed up in 80 s",
    ]
