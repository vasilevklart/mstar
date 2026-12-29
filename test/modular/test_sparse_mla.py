"""sparse_mla on CPU: the torch reference against a masked dense softmax, a sharded row
selection against the unsharded one, the plan's packed layout and its workspace."""
import sys
import types

import numpy as np
import pytest
import torch

from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.dsa import sparse_mla

CPU = torch.device("cpu")


def _workspace():
    return Workspace.for_device(CPU, "dsa")


def test_reference_is_masked_dense_softmax():
    torch.manual_seed(2)
    heads, rank, kpe, page = 4, 32, 8, 8
    latent = torch.randn(7, page, rank + kpe)
    picks = [[0, 1, 3], [4, 5, 6, 7, 12, 13, 14, 15, 20], list(range(16)) + [48, 49]]
    slots = torch.full((3, 20), -1, dtype=torch.int32)
    for r, ps in enumerate(picks):
        slots[r, :len(ps)] = torch.tensor(ps)
    q_nope, q_pe = torch.randn(3, heads, rank), torch.randn(3, heads, kpe)
    out = sparse_mla.reference(q_nope, q_pe, latent, slots, [len(p) for p in picks], 0.3)
    flat = latent.view(-1, rank + kpe)
    for r, ps in enumerate(picks):
        keys = flat[ps]
        query = torch.cat([q_nope[r], q_pe[r]], dim=-1)
        ref = ((query @ keys.T) * 0.3).softmax(-1) @ keys[:, :rank]
        assert torch.allclose(out[r], ref, atol=1e-5)


def test_reference_runs_fp32_under_autocast():
    torch.manual_seed(3)
    latent = torch.randn(4, 8, 40)
    slots = torch.randperm(32)[:12].int().view(2, 6)
    q_nope, q_pe = torch.randn(2, 4, 32), torch.randn(2, 4, 8)
    want = sparse_mla.reference(q_nope, q_pe, latent, slots, [6, 4], 0.3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = sparse_mla.reference(q_nope, q_pe, latent, slots, [6, 4], 0.3)
    assert torch.equal(got, want)


class _FakeGroup:
    """A TP group of ``world`` ranks run one after another: all_gather returns the blocks
    every rank has produced so far, a filler for the rest."""

    def __init__(self, world):
        self.world_size, self.rank, self.blocks = world, 0, {}

    def all_gather(self, t, dim=0):
        self.blocks[self.rank] = t
        filler = torch.full_like(t, -7)
        return torch.cat([self.blocks.get(r, filler) for r in range(self.world_size)], dim=dim)


@pytest.mark.parametrize("world, r0, r1", [(4, 10, 333), (3, 0, 1000), (8, 5, 517)])
def test_a_sharded_selection_comes_back_as_each_ranks_own_slots(world, r0, r1):
    """The ranks hold the request in different pages: each selects a block of rows in its own
    slots, and every rank gets the whole selection back in its own slots."""
    page, n_pages = 4, 256
    pages = [torch.randperm(400, generator=torch.Generator().manual_seed(r))[:n_pages].int()
             for r in range(world)]
    # row r picks positions r, r - 7, r // 2, then nothing
    rows = torch.arange(n_pages * page)[:, None]
    picks = torch.cat([rows, rows - 7, rows // 2, torch.full_like(rows, -1)], 1).clamp_min(-1)
    picks = picks.to(torch.int32)

    def slots_on(rank, positions):
        return sparse_mla.RequestPages(pages[rank], page).to_slots(positions)

    group = _FakeGroup(world)
    for rank in range(world):  # the last rank's call sees every block
        group.rank = rank
        got = sparse_mla.select_rows(
            lambda a, b: slots_on(group.rank, picks[a:b]), r0, r1, 4,
            torch.device("cpu"), group, sparse_mla.RequestPages(pages[rank], page), min_rows=64)
    assert torch.equal(got, slots_on(world - 1, picks[r0:r1]))


def test_the_plan_runs_on_one_intra_op_thread():
    """The plan narrows its thread to one intra-op thread and gives the caller its count back,
    also when the plan raises."""
    seen = []

    class Wrapper:
        def plan(self, *args):
            seen.append(torch.get_num_threads())

    class Fails:
        def plan(self, *args):
            raise RuntimeError("plan failed")

    before = torch.get_num_threads()
    torch.set_num_threads(2)  # so CI's OMP_NUM_THREADS=1 can't pass it without the narrowing
    try:
        sparse_mla._plan(_workspace(), Wrapper(), torch.zeros(4, dtype=torch.int32), [2, 1], 4, 512,
                         64, 0.1)
        assert seen == [1]
        assert torch.get_num_threads() == 2
        with pytest.raises(RuntimeError, match="plan failed"):
            sparse_mla._plan(_workspace(), Fails(), torch.zeros(4, dtype=torch.int32), [2, 1], 4,
                             512, 64, 0.1)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


def test_pack_lays_the_slots_out_as_the_plan_describes():
    """The plan describes packed rows, which FlashInfer >= 0.7 checks against each row's
    length, and ``_pack`` lays the slots out the same way."""
    seen = {}

    class Wrapper:
        def plan(self, qo, kv, indices, lens, *args):
            seen.update(kv=kv, lens=lens)

    sparse_mla._plan(_workspace(), Wrapper(), torch.zeros(10, dtype=torch.int32), [2, 3, 1], 4,
                     512, 64, 0.1)
    slots = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32]], dtype=torch.int32)
    dst = torch.full((3 * 3 + 1,), -7, dtype=torch.int32)
    sparse_mla._pack(dst, slots, seen["kv"], seen["lens"])
    # what a row leaves unused lands on the spare last entry as it is: _pack only moves slots,
    # since an op on them would be kernels more per DSA layer in every decode step's graph
    assert dst[:9].tolist() == [10, 11, 20, 21, 22, 30, -7, -7, -7]
    assert dst[9].item() in (12, 22, 31, 32)


@pytest.fixture
def planned(monkeypatch):
    """The lengths of each plan FlashInfer makes, with its wrapper and CUDA's events faked. An event's waits are
    counted in ``planned.waits``."""

    class Planned(list):
        waits = 0

    planned = Planned()

    class Wrapper:
        _backend = "fa2"

        def __init__(self, *args, **kwargs):
            pass

        def plan(self, qo, kv, indices, lens, *args):
            planned.append(lens.tolist())

    class Event:
        def record(self):
            pass

        synchronize = record

        def wait(self):
            planned.waits += 1

    fake = types.ModuleType("flashinfer")
    fake.mla = types.SimpleNamespace(BatchMLAPagedAttentionWrapper=Wrapper)
    monkeypatch.setitem(sys.modules, "flashinfer", fake)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    return planned


def test_a_graph_plan_is_kept_only_for_the_lengths_it_was_made_with(planned):
    """A window's plan stands while its rows' lengths do, whether the caller hands over a new list of them or changes
    the last one in place."""
    plan = sparse_mla.SparseGraphPlan(2, 4, _workspace())
    lens = [1, 3]

    def step(slots):
        plan.plan(lens, 4, 512, 64, 0.1, packed=np.array(slots, dtype=np.int32))
        return plan.indices[:4].tolist()

    step([5, 6, 7, 8])
    assert step([9, 6, 7, 8]) == [9, 6, 7, 8] and planned == [[1, 3]]
    lens[:] = [2, 2]
    step([5, 6, 7, 8])
    assert planned == [[1, 3], [2, 2]]


def test_a_dsa_step_whose_rows_attend_as_many_picks_as_the_last_one_keeps_its_plan(planned):
    """A row past the picks attends all of them at every length, so its decode steps share one plan. A row still short
    of them changes the plan each step. The kept plan's copies may be on the stream a step was planned ahead on, so the
    step that keeps it waits for them."""
    zeros = torch.zeros(8, dtype=torch.int32)
    plan = sparse_mla.SparseGraphPlan(2, 4, _workspace(), planned_slots=zeros)

    def step(*lens):
        plan.plan(list(lens), 4, 512, 64, 0.1)

    step(4, 9)
    step(5, 10)
    step(700, 4)
    assert planned == [[4, 4]] and planned.waits == 2
    step(3, 10)
    assert planned == [[4, 4], [3, 4]]
    step(4, 11)
    assert planned == [[4, 4], [3, 4], [4, 4]] and planned.waits == 2
    # another scale is another plan
    plan.plan([4, 4], 4, 512, 64, 0.2)
    assert len(planned) == 4


def test_a_plan_short_of_workspace_grows_it_until_it_is_sealed():
    """FlashInfer reports a short float workspace when it plans. The plan's workspace grows
    and it plans again; once it is sealed a captured graph may hold the address, so the plan is
    refused."""
    workspace = _workspace()
    need = 3 << 20

    class Wrapper:
        def plan(self, *args):
            have = workspace.tensor.numel()
            if have < need:  # as FlashInfer's MLA wrapper reports it, from each backend it tried
                raise ValueError("No supported planned MLA backend: "
                                 f"fa3: fa3 MLA needs {need} float workspace bytes for partial outputs and LSE.; "
                                 f"fa2: fa2 MLA needs {need} float workspace bytes for partial outputs and LSE.")

    def plan():
        sparse_mla._plan(workspace, Wrapper(), torch.zeros(4, dtype=torch.int32), [2, 1], 4, 512,
                         64, 0.1)

    plan()
    assert workspace.tensor.numel() == need
    need = 8 << 20
    workspace.seal()
    with pytest.raises(RuntimeError, match="captured graph can hold its address"):
        plan()
    assert workspace.tensor.numel() == 3 << 20
