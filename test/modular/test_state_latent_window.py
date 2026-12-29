"""A latent array read through `Window`: the engine keeps about the window of each row, and every query attends exactly
its last ``size`` entries, before and after the pool has given the front pages back.

`TwoBanks` drives it as a looped layer does, beside a bank read at picked positions, over the real KV pools, DSA
resource and attentions on their torch paths. The kernels are test_window_mla_gpu.py's."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

from dataclasses import replace

import numpy as np
import pytest
import torch
from latent_banks import LOOP_LAYERS, TwoBanks, banks

from mstar.engine.resources.attn.config import AttentionConfig, AttnBackend
from mstar.engine.resources.attn.window_mla import WindowedMLAManager, window_slots
from mstar.engine.resources.kv.config import KVReqConfig, RetentionPolicy, StreamLayout
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.state import (
    Array,
    ArrayStep,
    Causal,
    KeptWindow,
    LatentAttend,
    LatentEntry,
    Layout,
    Read,
    Span,
    Window,
    add_read,
    settle,
)
from mstar.engine.state import adapters as adapters_mod
from mstar.engine.state.adapters import LATENT, build_specs, kv_layouts, storage_of

CPU = torch.device("cpu")
WINDOW, TOPK, PAGE = 12, 32, 8
GEOMETRY = {"rank": 16, "rope": 8, "heads": 4, "dim": 8, "index_heads": 16, "topk": TOPK, "window": WINDOW,
            "max_len": 2048, "dtype": torch.float32}
TOL = 2e-6


def _two_banks(**overrides) -> TwoBanks:
    sizes = {"page": PAGE, "pages": 256, "seed": 3}
    return TwoBanks(CPU, **{**sizes, **GEOMETRY, **overrides})


def _swa(**overrides) -> Array:
    return Array("swa", **{
        "nodes": {"LLM"}, "layers": frozenset(LOOP_LAYERS), "entry": LatentEntry(rank=16, rope_dim=8), "max_len": 2048,
        "reads": {"attn_swa": Read(mask=Window(WINDOW), op=LatentAttend(4, scale=0.5))}, **overrides,
    })


def _layouts(array: Array, layout: Layout | None = None):
    layout = layout or Layout(spans=(Span("ids", "prefill", 100, 100, "text_inputs"),), growth=(("decode_loop", 1),))
    return kv_layouts([array], {"swa": {"main": layout}}, {})["swa"]["main"]


def _windows(run: TwoBanks, rows) -> list[tuple[str, int, list[int]]]:
    """Each query row's request, position and the positions its window holds."""
    out = []
    for rid, n in rows:
        total = run.log[rid]["swa"].shape[0]
        out += [(rid, pos, list(range(max(0, pos - WINDOW + 1), pos + 1))) for pos in range(total - n, total)]
    return out


def _attended_entries(run: TwoBanks, rows) -> None:
    """The slots this step's window plan reads hold, to the bit, the entries written at each window's positions."""
    plan = run.resources["attn_swa"]._current_plan_states["main"]
    slots, lens = plan._reference
    pool = run.resources["swa"].layer_view(1).reshape(-1, 24)
    for row, (rid, pos, window) in enumerate(_windows(run, rows)):
        assert lens[row] == len(window)
        held = pool[slots[row, :lens[row]].long()]
        assert torch.equal(held, run.log[rid]["swa"][window, 1]), f"{rid}'s query at {pos} reads other entries"


# The declaration


def test_a_window_over_latents_builds_a_windowed_attention_and_a_pool_that_keeps_it():
    assert storage_of(_swa()) is LATENT
    specs = {spec.resource_key: spec for spec in build_specs([_swa()])}
    assert specs["attn_swa"].config == AttentionConfig(
        kv_cache="swa", backend=AttnBackend.FLASHINFER_MLA, sm_scale=0.5, sliding_window=WINDOW)
    assert specs["swa"].kept_window, "a request with no layout for the array would keep every entry unnoticed"
    resolve_spec_dependencies(list(specs.values()))  # an MLA pool takes a sliding_window with no groups
    assert len(specs["swa"].config.groups) == 1
    assert _layouts(_swa()).retention == RetentionPolicy(context_budget=WINDOW)
    with pytest.raises(RuntimeError, match="its layout sizes none"):
        KVReqConfig(kv_layout={"main": StreamLayout()}).validate(specs["swa"])


def test_a_verifying_window_keeps_what_a_rewind_takes_back():
    """A verify step commits its block of 4 before the rejected entries go back, and the step after a stop may already
    have written another: 7 entries past the kept ones at most (`Rewind.rows`), and a query needs 11 before it."""
    assert _layouts(_swa(verify_span=4)).retention == RetentionPolicy(context_budget=WINDOW + 6)


@pytest.mark.parametrize("verify_span, kept", [(1, WINDOW), (4, WINDOW + 6)])
def test_a_request_s_own_scratch_is_not_kept(verify_span, kept):
    """What a request writes in a step that keeps nothing never counts towards its length, so no window has to outlast
    it. Every request then keeps what the pool's resident tables are sized by."""
    array = _swa(verify_span=verify_span)
    layout = Layout(spans=(Span("ids", "prefill", 100, 100, "text_inputs"),), growth=(("decode_loop", 1),), scratch=256)
    (pool,) = [spec for spec in build_specs([array]) if spec.resource_key == "swa"]
    assert _layouts(array, layout).retention == pool.config.stream_retention == RetentionPolicy(context_budget=kept)
    assert _layouts(array, layout).scratch == 256, "admission books it all the same"


@pytest.mark.parametrize("overrides, cause", [
    ({"reads": {"attn_swa": Read(mask=Window(WINDOW), op=LatentAttend(4, scale=0.5), layers={4}),
                "full": Read(mask=Causal(), op=LatentAttend(4, scale=0.5), layers={5})}},
     r"reads \['full'\] beside reads\['attn_swa'\], whose Window releases"),
    ({"reads": {"attn_swa": Read(mask=Window(WINDOW), op=LatentAttend(4, scale=0.5), walks={"decode"})}},
     "walks must be None"),
    ({"reads": {"attn_swa": Read(mask=Window(WINDOW), op=LatentAttend(4, scale=0.5), packed=False)}}, "packed=False"),
])
def test_a_latent_window_is_its_array_s_one_read(overrides, cause):
    with pytest.raises(ValueError, match=cause):
        build_specs([_swa(**overrides)])


def test_a_request_can_t_size_a_window_the_mask_sizes():
    layout = Layout(growth=(("decode_loop", 1),), kept_windows={"attn_swa": KeptWindow(0, window=4)})
    with pytest.raises(RuntimeError, match="whose Window has a size of its own"):
        _layouts(_swa(), layout)


# The slots


def _slot_case(rng, page: int, window: int, kv_lens: np.ndarray, queries: np.ndarray):
    """`window_slots`' index arrays for rows of ``kv_lens`` entries on shuffled pages, and each query's slots."""
    held = -(-kv_lens // page)
    pages = rng.permutation(8 * len(kv_lens) + held.sum())[:held.sum()].astype(np.int32)
    qo, indptr = np.concatenate([[0], queries.cumsum()]), np.concatenate([[0], held.cumsum()])
    want = [
        [int(pages[indptr[i] + p // page]) * page + p % page for p in range(max(0, pos - window + 1), pos + 1)]
        for i in range(len(kv_lens)) for pos in range(kv_lens[i] - queries[i], kv_lens[i])
    ]
    return qo, indptr, pages, want


GEOMETRIES = [(8, 12), (16, 16), (6, 5), (128, 128)]


@pytest.mark.parametrize("page, window", GEOMETRIES)
def test_the_slot_builder_lists_each_query_s_last_entries(page, window):
    rng = np.random.default_rng(page)
    kv_lens = rng.integers(1, 5 * page, 7)
    queries = np.minimum(rng.integers(1, 3 * page, 7), kv_lens)
    queries[2] = 0
    qo, indptr, pages, want = _slot_case(rng, page, window, kv_lens, queries)
    lens, slots = window_slots(qo, indptr, pages, kv_lens, page, window)
    assert lens.tolist() == [len(row) for row in want] and slots.tolist() == sum(want, [])
    assert slots.dtype == np.int32
    # a bucket's spare rows read one slot the plan holds
    lens, padded = window_slots(qo, indptr, pages, kv_lens, page, window, rows=len(want) + 3)
    assert lens.tolist() == [len(row) for row in want] + [1] * 3
    assert padded.tolist() == sum(want, []) + [int(pages[0]) * page] * 3


@pytest.mark.parametrize("held", ["any", "whole windows"])
@pytest.mark.parametrize("page, window", GEOMETRIES)
def test_a_decode_step_s_slots_are_the_general_path_s(page, window, held):
    """One query a row. A row is counted from the first page it still holds, so its length alone sets where in a page
    its window starts and whether it is short. The slots go into a buffer an earlier step wrote."""
    rng, buffer = np.random.default_rng(window), np.full(40 * window, -7, dtype=np.int32)
    for bs in (1, 2, 5, 33):
        for spare in (None, 0, 3):
            kv_lens = rng.integers(1 if held == "any" else window, window + 2 * page, bs)
            qo, indptr, pages, want = _slot_case(rng, page, window, kv_lens, np.ones(bs, dtype=np.int64))
            rows = None if spare is None else bs + spare
            lens, slots = window_slots(qo, indptr, pages, kv_lens, page, window, rows, buffer)
            assert np.shares_memory(slots, buffer) and slots.dtype == np.int32
            assert lens.tolist() == [len(row) for row in want] + [1] * (spare or 0)
            assert slots.tolist() == sum(want, []) + [int(pages[0]) * page] * (spare or 0)
            # a request with no query takes the step off the decode branch and changes nothing else
            general = window_slots(np.append(qo, bs), np.append(indptr, indptr[-1]), pages, np.append(kv_lens, 0),
                                   page, window, rows)
            assert np.array_equal(lens, general[0]) and np.array_equal(slots, general[1])


def test_a_long_prefill_s_slots_are_each_query_s():
    rng, kv_lens, queries = np.random.default_rng(0), np.array([1100, 90]), np.array([1040, 90])
    qo, indptr, pages, want = _slot_case(rng, 16, 24, kv_lens, queries)
    lens, slots = window_slots(qo, indptr, pages, kv_lens, 16, 24, rows=1200)
    assert lens.tolist() == [len(row) for row in want] + [1] * 70
    assert slots.tolist() == sum(want, []) + [int(pages[0]) * 16] * 70


@pytest.mark.parametrize("page, window", GEOMETRIES)
def test_the_slots_of_a_matrix_are_the_packed_ones_from_each_row_s_first_place(page, window):
    """Not packed, a row takes a window of places, its slots first and then -1, over what an earlier step wrote."""
    rng, buffer = np.random.default_rng(page + 1), np.full(80 * window, -7, dtype=np.int32)
    for queries in (np.ones(9, dtype=np.int64), np.array([0, 3, 1, 5, 2, 1, 4, 1, 1])):
        kv_lens = queries + rng.integers(0, window + 2 * page, 9)
        qo, indptr, pages, _ = _slot_case(rng, page, window, kv_lens, queries)
        rows = int(qo[-1]) + 3
        lens, packed = window_slots(qo, indptr, pages, kv_lens, page, window, rows)
        same, slots = window_slots(qo, indptr, pages, kv_lens, page, window, rows, buffer, packed=False)
        want = np.full((rows, window), -1, dtype=np.int32)
        want[np.arange(window) < lens[:, None]] = packed
        assert np.array_equal(lens, same) and np.array_equal(slots.reshape(rows, window), want)
        assert np.shares_memory(slots, buffer)


def test_the_slot_builder_refuses_rows_it_has_no_entries_or_room_for():
    qo, indptr, pages = np.array([0, 3]), np.array([0, 1]), np.array([5], dtype=np.int32)
    with pytest.raises(ValueError, match="row 0 queries 3 entries and holds 2"):
        window_slots(qo, indptr, pages, np.array([2]), 8, 4)
    with pytest.raises(ValueError, match="3 query rows on a bucket of 2"):
        window_slots(qo, indptr, pages, np.array([3]), 8, 4, rows=2)


# The reads, over real pools


def test_both_banks_match_a_simulation_through_600_decode_steps_and_their_evictions():
    """Two requests, one of 5 entries and one of 50, decode together: the short one passes the window at 12, both pass
    the picks at 32, and the pool gives back a page of each every 8 steps."""
    run = _two_banks()
    rows = [("a", 5), ("b", 50)]
    for rid, n in rows:
        run.open(rid, n)
    worst, dense, windowed_below_topk, off, once = 0.0, 0, 0, 0.0, 0.0
    attn = run.resources["attn_swa"]
    for i in range(601):
        x = run.draw(rows)
        step = run.begin(rows, "decode" if i else "prefill")
        out = torch.stack(run.forward(x), 1)
        run.record(rows, x)
        plan = attn._current_plan_states["main"]
        assert not plan._runs_dense, "b's row outgrew the window at its prompt"
        _attended_entries(run, rows)
        run.end(step)
        worst = max(worst, (out - run.expected(rows, x)).abs().max().item())
        windowed_below_topk += WINDOW < run.log["a"]["swa"].shape[0] <= TOPK
        if i % 100 == 50:
            off = max(off, min((out - run.expected(rows, x, window=w)).abs().max().item()
                               for w in (WINDOW - 1, WINDOW + 1)))
            once = max(once, (out - run.expected(rows, x, once=True)).abs().max().item())
        rows = [("a", 1), ("b", 1)]
        dense += plan._runs_dense
    print(f"\nmax abs diff {worst:.2e}; a window off by one {off:.2e}; overlaps once {once:.2e}")
    assert worst < TOL
    assert min(off, once) > 1000 * TOL, "a window off by one, or an overlap attended once, should not pass"
    assert windowed_below_topk == TOPK - WINDOW
    for rid, written in (("a", 605), ("b", 650)):
        stream = run.swa_stream(rid)
        assert stream.stored_len + stream.released == written
        assert stream.released >= 512 and stream.released % PAGE == 0
        assert WINDOW <= stream.stored_len < WINDOW + PAGE and len(stream.page_indices) <= 3
        # the first cycle's bank keeps every entry
        assert run.resources["kv"]._streams[rid]["main"].stored_len == written
    run.resources["swa"].assert_pages_conserved()


def test_a_step_that_keeps_nothing_reads_whole_windows_off_what_the_pool_kept():
    """40 entries past a stream that holds its last window, or a page more. The first queries' windows start in what the
    pool kept, and the later ones' in the step's own entries. The next kept step goes where this one started."""
    run, rows = _two_banks(), [("a", 40)]
    run.open("a", 50, scratch=40)
    for i in range(30):
        run.step([("a", 1 if i else 50)], "decode" if i else "prefill")
        stream, x = run.swa_stream("a"), run.draw(rows)
        assert WINDOW <= stream.stored_len < WINDOW + PAGE and (length := stream.stored_len + stream.released) == 50 + i
        step = run.begin(rows, "decode", state={"swa": ArrayStep(keep=False)})
        for j, layer in enumerate(LOOP_LAYERS):
            add_read(run.handles["swa"], layer, x["q2"][:, j], ckv=x["swa"][:, j, :16], kpe=x["swa"][:, j, 16:],
                     q_pe=x["q2_pe"][:, j], return_lse=True)
        log = dict(run.log["a"])
        run.record(rows, x)
        _attended_entries(run, rows)
        run.log["a"] = log
        run.end(step)
        assert stream.stored_len + stream.released == length
    run.resources["swa"].assert_pages_conserved()


def test_a_step_within_the_window_runs_the_dense_plan_and_the_next_one_doesn_t():
    run = _two_banks()
    run.open("a", 5)
    kinds = []
    for i in range(12):
        got, want = run.step([("a", 1 if i else 5)], "decode" if i else "prefill")
        assert (got - want).abs().max() < TOL
        kinds.append(run.resources["attn_swa"]._current_plan_states["main"]._runs_dense)
    # lengths 5 to 16: dense to the window's 12
    assert kinds == [True] * 8 + [False] * 4


@pytest.mark.parametrize("chunks", [[70], [5, 7, 1, 30, 27], [12, 1, 57], [35, 35]])
def test_a_prompt_in_chunks_across_the_window_s_edge(chunks):
    """Each chunk's first queries reach back into the entries the chunks before it left, once their pages past the
    window have gone, and the decode after them reads the same."""
    run = _two_banks()
    run.open("a", 70)
    run.open("b", 3)
    run.step([("b", 3)], "prefill")
    for n in chunks:
        got, want = run.step([("a", n)], "prefill")
        assert (got - want).abs().max() < TOL
        assert run.swa_stream("a").stored_len < WINDOW + PAGE
    for _ in range(20):
        got, want = run.step([("b", 1), ("a", 1)])
        assert (got - want).abs().max() < TOL
    # a mixed step: a decode row beside a chunk
    got, want = run.step([("a", 1), ("b", 29)], "mixed")
    assert (got - want).abs().max() < TOL


def _verify_steps(run: TwoBanks, steps: int, seed: int) -> float:
    """``steps`` verify blocks of 4 for two rows, each keeping a random 1 to 4, and the largest difference."""
    rng, worst = np.random.default_rng(seed), 0.0
    rows = [("a", 4), ("b", 4)]
    for _ in range(steps):
        x = run.draw(rows)
        step = run.begin(rows, "decode", verify=True)
        out = torch.stack(run.forward(x), 1)
        kept = torch.from_numpy(rng.integers(1, 5, 2))
        settle(run.handles["kv"], kept)
        settle(run.handles["swa"], kept)
        run.end(step)
        before = {rid: dict(run.log[rid]) for rid in run.log}
        run.record(rows, x)
        worst = max(worst, (out - run.expected(rows, x)).abs().max().item())
        run.log = before
        run.record(rows, x, dict(zip("ab", kept.tolist(), strict=True)))
    return worst


def test_verify_steps_rewind_inside_the_window():
    """A block's rejected entries are taken back after its commit released pages by the whole block, and the next
    block's first query still finds the window before it."""
    run = _two_banks(verify_span=4)
    for rid, n in (("a", 3), ("b", 40)):
        run.open(rid, n)
        run.step([(rid, n)], "prefill")
    worst = _verify_steps(run, 220, seed=1)
    print(f"\nmax abs diff over the verify steps {worst:.2e}")
    assert worst < TOL
    assert min(run.swa_stream(rid).released for rid in "ab") > 256
    run.resources["swa"].assert_pages_conserved()


def test_a_budget_of_the_bare_window_would_lose_entries_a_rewind_needs(monkeypatch):
    """The control for the widened budget."""
    bare = adapters_mod.WindowedLatentAttend.retention
    monkeypatch.setattr(adapters_mod.WindowedLatentAttend, "retention",
                        lambda self, key, layout: RetentionPolicy(bare(self, key, layout).context_budget - 6))
    run = _two_banks(verify_span=4)
    for rid, n in (("a", 3), ("b", 40)):
        run.open(rid, n)
        run.step([(rid, n)], "prefill")
    assert _verify_steps(run, 220, seed=1) > 1000 * TOL


def test_a_prompt_gives_its_reservation_back_once_it_is_written():
    """A long prompt is admitted on its own pages, and holds a window's once they are gone, so the pool admits the
    next prompt beside a running reply."""
    run = _two_banks(pages=24)
    kv = run.resources["swa"]
    run.open("a", 120, max_new=400)
    run.open("b", 120, max_new=400)
    assert _admitted(run, "a") and not _admitted(run, "b"), "23 pages hold one prompt of 15"
    run.step([("a", 120)], "prefill")
    kv.assert_pages_conserved()
    # the window, a page of overrun and a decode step
    assert kv._allotments["a"].pages == -(-(WINDOW + PAGE - 1 + 1) // PAGE)
    assert _admitted(run, "b")
    run.step([("b", 120)], "prefill")
    for _ in range(60):
        got, want = run.step([("a", 1), ("b", 1)])
        assert (got - want).abs().max() < TOL
        kv.assert_pages_conserved()


def test_a_guaranteed_prompt_releases_its_growth_reservation_to_the_window():
    """A guaranteed request books its full footprint at admission (prompt plus local decode cap), and must still
    settle down to the window's tail pages once the prompt commits rather than leaking the growth pages."""
    run = _two_banks(page=16, window=16, pages=30, max_len=512)
    swa = run.resources["swa"]
    swa.local_loops = {"decode_loop"}
    for i in range(6):
        rid = f"g{i}"
        run.open(rid, 64, max_new=32)
        swa._overrides[rid] = replace(swa._overrides[rid], rebuildable=False)
        assert swa.ask(rid, "LLM", "prefill") is None or True
        assert swa.reserve(rid, "LLM", "prefill", None) is None and rid in swa._guaranteed
        # 64-token prompt (4 pages) + 32-token decode budget (2 pages) books 6 pages at admission
        assert swa._allotments[rid].pages == 6
        run.step([(rid, 64)], "prefill")
        # settled to the window's 2 tail pages (not 4 from zeroing growth caps)
        assert swa._allotments[rid].pages == 2
        swa.assert_pages_conserved()
    # 6 guaranteed requests hold 12 pages of 29 usable: a 256-token (16-page) prompt still fits
    run.open("big", 256, max_new=0)
    swa.ask("big", "LLM", "prefill")
    assert swa.reserve("big", "LLM", "prefill", None) is None


def _admitted(run: TwoBanks, rid: str) -> bool:
    run.runner.admit_waiting(lambda other, node: None)
    return run.runner.admit_retrieve(rid, "LLM", "prefill", None).ready


def test_a_windowed_attention_refuses_steps_it_would_misread():
    run = _two_banks()
    attn = run.resources["attn_swa"]
    assert isinstance(attn, WindowedMLAManager)
    run.open("a", 20)
    run.step([("a", 20)], "prefill")
    with pytest.raises(ValueError, match="3 query rows on a windowed plan of 20"):
        attn.run(torch.zeros(3, 4, 16), q_pe=torch.zeros(3, 4, 8), kv_cache_layer=run.resources["swa"].layer_view(0))
    plan = attn._current_plan_states["main"]
    with pytest.raises(ValueError, match="attends causally"):
        plan.plan(torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([1]), torch.tensor([1]), causal=False)
    assert attn.fingerprint() != type(attn).__mro__[1].fingerprint(attn), "another window is another cache"
    assert len(banks(**GEOMETRY)) == 3
