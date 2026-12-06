"""``KVManager.correct_len``: a verify step's rejected tail taken back."""

from __future__ import annotations

import sys

import pytest
import torch

sys.path.insert(0, ".")

from mstar.engine.resources import Segment, StepContext
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager

PAGE_SIZE = 4


class _StubTransferManager:
    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del transfer_info, kwargs
        return False

    def remove_request(self, request_id):
        del request_id


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransferManager)


def _make_manager(max_num_pages: int = 8) -> KVManager:
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=4,
        max_seq_len=max_num_pages * PAGE_SIZE, max_num_pages=max_num_pages,
        page_size=PAGE_SIZE,
    )
    mgr = KVManager(
        cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    mgr.ingest_request("r")
    return mgr


def _ctx() -> StepContext:
    return StepContext(request_ids=("r",), graph_walk="decode", slot=0, capture=False)


def _step(mgr: KVManager, span: int):
    step = KVStep(segments=(Segment("r", "main", span),))
    assert mgr.admit(step, _ctx()).ok
    out = mgr.plan(step, _ctx())
    mgr.commit(step, _ctx())
    return out["main"].views[0]


def _stream(mgr: KVManager):
    return mgr._streams["r"]["main"]


def test_correct_len_shortens_the_stream_and_keeps_its_pages():
    mgr = _make_manager()
    _step(mgr, 6)  # two pages
    pages = list(_stream(mgr).page_indices)
    gen = _stream(mgr).generation

    mgr.correct_len("r", "main", -4)

    assert _stream(mgr).stored_len == 2
    assert _stream(mgr).page_indices == pages
    assert _stream(mgr).generation == gen + 1
    assert mgr._arena.num_free == 8 - 1 - len(pages)  # sink + the two
    mgr.assert_pages_conserved()
    # the next step plans from the shortened length
    view = _step(mgr, 1)
    assert (view.length, view.to_compute) == (3, 1)
    assert view.page_idxs == pages[:1]


def test_zero_is_a_no_op_and_a_rewind_past_zero_clamps():
    mgr = _make_manager()
    _step(mgr, 3)
    gen = _stream(mgr).generation
    mgr.correct_len("r", "main", 0)
    assert (_stream(mgr).stored_len, _stream(mgr).generation) == (3, gen)
    mgr.correct_len("r", "main", -5)
    assert _stream(mgr).stored_len == 0


def test_refused_between_admit_and_commit():
    """The admitted step's plan addresses the old length; moving it under the
    step would put the step's writes and the committed length out of step."""
    mgr = _make_manager()
    _step(mgr, 5)
    step = KVStep(segments=(Segment("r", "main", 1),))
    assert mgr.admit(step, _ctx()).ok
    with pytest.raises(AssertionError, match="between admit and commit"):
        mgr.correct_len("r", "main", -2)
    assert _stream(mgr).stored_len == 5
    mgr.plan(step, _ctx())
    mgr.commit(step, _ctx())
    mgr.correct_len("r", "main", -2)
    assert _stream(mgr).stored_len == 4


@pytest.mark.parametrize(("span", "back"), [(12, -8), (8, -2)], ids=["to-its-start", "inside-it"])
def test_a_rewind_into_a_sealed_page_is_refused_before_the_length_moves(span, back):
    """The next write would land on a page the prefix index shares, which no verifying array's pool has
    (`_kv_label_problems` refuses its keys)."""
    mgr = _make_manager()
    _step(mgr, span)
    pages = list(_stream(mgr).page_indices)
    mgr._arena.retain(pages[1:2])  # a second owner reads page 1
    mgr._arena.seal(pages[1:2])

    with pytest.raises(AssertionError, match="rewound into a sealed page"):
        mgr.correct_len("r", "main", back)

    assert (_stream(mgr).stored_len, _stream(mgr).page_indices) == (span, pages)


def test_a_commit_to_a_stream_offloaded_mid_step_is_refused():
    """An offload claims no stream a step is admitted on, and a host copy taken under the step would predate it."""
    mgr = _make_manager()
    _step(mgr, 4)
    step = KVStep(segments=(Segment("r", "main", 2),))
    assert mgr.admit(step, _ctx()).ok
    mgr.plan(step, _ctx())
    _stream(mgr).offloaded = True

    with pytest.raises(AssertionError, match="offloaded mid-step"):
        mgr.commit(step, _ctx())


def test_a_rewind_above_the_sealed_pages_keeps_them():
    mgr = _make_manager()
    _step(mgr, 10)
    pages = list(_stream(mgr).page_indices)
    mgr._arena.retain(pages[:1])
    mgr._arena.seal(pages[:1])

    mgr.correct_len("r", "main", -3)  # back to 7, page 0 untouched

    assert _stream(mgr).page_indices == pages


def test_the_position_rewinds_beside_the_kv_length():
    """A verify step's rejected rows come back from the position too, never below zero."""
    from mstar.engine.resources.position.config import PositionConfig
    from mstar.engine.resources.position.manager import RopeManager

    pos = RopeManager(config=PositionConfig(kv_cache="kv"), device=torch.device("cpu"))
    pos.ingest_request("r")
    pos.correct_len("r", "main", 7)
    pos.correct_len("r", "main", -3)
    assert pos.position("r", "main") == 4
    pos.correct_len("r", "main", -10)
    assert pos.position("r", "main") == 0
