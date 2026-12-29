"""The windowed latent read on FlashInfer's kernels, GLM-5.4's latent dims: both banks of a looped layer and their
merge against one fp64 softmax over the entries the test wrote, eager and replayed from CUDA graphs, past the window,
past the picks and through the pool's evictions. Errors are counted against what bf16 allows (`TwoBanks.bf16_error`)."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import numpy as np
import pytest
import torch
from latent_banks import TwoBanks

from mstar.engine.resources.attn.window_mla import window_slots
from mstar.engine.resources.base import CGSlotSpec
from mstar.engine.resources.dsa import sparse_mla, trtllm_mla
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.engine.state import settle
from mstar.utils.h2d import PinnedStager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = torch.device("cuda")
WINDOW, TOPK, PAGE = 128, 256, 128
GEOMETRY = {"rank": 512, "rope": 64, "heads": 8, "dim": 128, "index_heads": 16, "topk": TOPK, "window": WINDOW,
            "max_len": 2048, "dtype": torch.bfloat16}


@pytest.fixture(autouse=True, params=["trtllm", "flashinfer"])
def kernel(request, monkeypatch):
    """Each test on both kernels a sparse read may run on, where the GPU has both."""
    if request.param == "flashinfer":
        monkeypatch.setattr(trtllm_mla, "usable", lambda *args: False)
    elif (why := trtllm_mla.refusal(DEV, GEOMETRY["heads"], GEOMETRY["rank"], GEOMETRY["rope"], PAGE)) is not None:
        pytest.skip(why)
    return request.param


def _two_banks(**overrides) -> TwoBanks:
    return TwoBanks(DEV, **{"page": PAGE, "pages": 64, "seed": 5, **GEOMETRY, **overrides})


def _prefill(run: TwoBanks, **rows: int) -> float:
    worst = 0.0
    for rid, n in rows.items():
        run.open(rid, n)
        worst = max(worst, run.bf16_error(*run.step([(rid, n)], "prefill")))
    return worst


def test_eager_steps_match_through_the_window_the_picks_and_550_evicting_steps():
    """Row a starts within the window (dense in both banks), b past it and within the picks (dense beside windowed), c
    past both."""
    run = _two_banks()
    worst = _prefill(run, a=100, b=200, c=300)
    largest, off, once = 0.0, [], []
    rows, kinds = [("a", 1), ("b", 1), ("c", 1)], set()
    for i in range(550):
        # a alone first, so its own steps cross the window's edge
        step_rows = rows[:1] if i < 40 else rows
        x = run.draw(step_rows)
        step = run.begin(step_rows, "decode")
        out = torch.stack(run.forward({k: t.to(DEV) for k, t in x.items()}), 1).float().cpu()
        kinds.add((run.resources["attn_swa"]._current_plan_states["main"]._runs_dense, run.picked[0] is None))
        run.record(step_rows, x)
        want = run.expected(step_rows, x)
        worst, largest = max(worst, run.bf16_error(out, want)), max(largest, (out - want).abs().max().item())
        if i % 100 == 60:
            off.append(min(run.bf16_error(out, run.expected(step_rows, x, window=w)) for w in (WINDOW - 1, WINDOW + 1)))
            once.append(run.bf16_error(out, run.expected(step_rows, x, once=True)))
        run.end(step)
    print(f"\neager max abs diff {largest:.2e}, {worst:.2f} of bf16's bound; a window off by one {min(off):.1f} to "
          f"{max(off):.1f}, overlaps once {min(once):.1f} to {max(once):.1f}")
    assert worst < 1
    assert min(off + once) > 2, "a window off by one, or an overlap attended once, should not pass"
    # both dense; dense picks beside a window; and picks beside a window
    assert kinds == {(True, True), (False, True), (False, False)}
    for rid in "abc":
        stream = run.swa_stream(rid)
        assert stream.released >= 512 and len(stream.page_indices) <= 2
    run.resources["swa"].assert_pages_conserved()


def test_a_prompt_in_chunks_across_the_window_s_edge():
    run = _two_banks()
    run.open("a", 700)
    for n in (90, 60, 1, 249, 300):
        assert run.bf16_error(*run.step([("a", n)], "prefill")) < 1
    assert run.swa_stream("a").released == 512
    assert run.bf16_error(*run.step([("a", 1)])) < 1


def test_verify_steps_rewind_inside_the_window():
    run, rng = _two_banks(verify_span=4), np.random.default_rng(0)
    _prefill(run, a=60, b=290)
    rows, worst = [("a", 4), ("b", 4)], 0.0
    for _ in range(150):
        x = run.draw(rows)
        step = run.begin(rows, "decode", verify=True)
        out = torch.stack(run.forward({k: t.to(DEV) for k, t in x.items()}), 1).float().cpu()
        kept = torch.from_numpy(rng.integers(1, 5, 2)).to(DEV)
        for name in ("kv", "swa"):
            settle(run.handles[name], kept)
        before = {rid: dict(log) for rid, log in run.log.items()}
        run.record(rows, x)
        worst = max(worst, run.bf16_error(out, run.expected(rows, x)))
        run.log = before
        run.record(rows, x, dict(zip("ab", kept.tolist(), strict=True)))
        run.end(step)
    print(f"\nverify steps {worst:.2f} of bf16's bound")
    assert worst < 1 and min(run.swa_stream(rid).released for rid in "ab") >= 256


def _capture(run: TwoBanks, bucket: BucketKey):
    """The bucket's graph on slot 0, captured over dummy rows as the engine captures one: its input buffers, what it
    returns, and the graph."""
    lease = SlotLease(0, bucket)
    dummies = [(f"dummy{i}", bucket.num_tokens // bucket.bs) for i in range(bucket.bs)]
    for rid, _ in dummies:
        for name in ("kv", "swa"):
            run.resources[name].ingest_request(rid)
    x = {k: t.to(DEV) for k, t in run.draw(dummies).items()}
    step = run.begin(dummies, bucket.graph_walk, lease, capture=True)
    torch.stack(run.forward(x), 1)
    step.end_calls()
    torch.cuda.synchronize()
    for resource in run.resources.values():
        resource.seal_capture_buffers()
    step.begin_calls()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.stack(run.forward(x), 1)
    step.end_calls()
    run.runner.commit(step)
    for rid, _ in dummies:
        run.runner.remove_request(rid)
    return lease, x, out, run.picked, graph


def _size_buffers(run: TwoBanks, *buckets: BucketKey) -> None:
    slots = [CGSlotSpec(bucket, 0, None) for bucket in buckets]
    for resource in run.resources.values():
        resource.build_accelerator_graph_buffers(slots, max(b.bs for b in buckets), max(b.num_tokens for b in buckets))


def _replay(run: TwoBanks, captured, rows) -> float:
    """``rows`` on the captured graph, padded to its rows: the real ones' error (`TwoBanks.bf16_error`)."""
    lease, buffers, out, run.picked, graph = captured
    x = run.draw([row for row in rows if not isinstance(row[0], int)])
    tokens = x["q"].shape[0]
    step = run.begin(rows, lease.bucket.graph_walk, lease)
    for name, buffer in buffers.items():
        buffer.zero_()
        buffer[:tokens].copy_(x[name].to(DEV))
    graph.replay()
    got = out[:tokens].float().cpu()
    run.record(rows, x)
    error = run.bf16_error(got, run.expected(rows, x))
    run.runner.commit(step)
    return error


def test_captured_decode_replays_both_banks_and_the_merge_at_every_length():
    """One graph of four rows, two of them padding, replayed from inside the window past the picks and through the
    evictions: a captured decode is windowed whatever its lengths."""
    run = _two_banks()
    bucket = BucketKey("decode", 4, 4)
    _size_buffers(run, bucket)
    captured = _capture(run, bucket)
    worst = _prefill(run, a=3, b=250)
    for _ in range(420):
        worst = max(worst, _replay(run, captured, [("a", 1), ("b", 1), (-1, 1), (-2, 1)]))
    print(f"\ncaptured decode {worst:.2f} of bf16's bound")
    assert worst < 1
    assert min(run.swa_stream(rid).released for rid in "ab") >= 256
    # an eager step between replays leaves the graph's plan alone
    run.open("c", 40)
    run.step([("c", 40)], "prefill")
    assert _replay(run, captured, [("b", 1), ("c", 1), ("a", 1), (-1, 1)]) < 1


def test_captured_prefill_buckets_replay_prompts_of_any_length():
    """Two buckets of one slot share its slot list: a prompt shorter than the window, and ones past it."""
    run = _two_banks()
    buckets = [BucketKey("prefill", 1, 240), BucketKey("prefill", 1, 64)]
    _size_buffers(run, *buckets)
    large, small = (_capture(run, bucket) for bucket in buckets)
    worst = 0.0
    # the last two repeat their bucket's lengths after the other bucket wrote the list
    steps = [(large, 240), (small, 64), (large, 150), (small, 9), (large, 100), (small, 9), (large, 100)]
    for i, (captured, n) in enumerate(steps):
        rid = f"r{i}"
        run.open(rid, n)
        worst = max(worst, _replay(run, captured, [(rid, n)]), run.bf16_error(*run.step([(rid, 1)])))
    print(f"\ncaptured prefill {worst:.2f} of bf16's bound")
    assert worst < 1


def _index_arrays(kv_lens: np.ndarray, rng) -> tuple[torch.Tensor, ...]:
    """A decode step's KV plan over shuffled pages: a row of each of ``kv_lens``, one query each."""
    held = -(-kv_lens // PAGE)
    return tuple(torch.from_numpy(a.astype(np.int32)) for a in (
        np.arange(len(kv_lens) + 1), np.concatenate([[0], held.cumsum()]), rng.permutation(held.sum()),
        kv_lens - (held - 1) * PAGE))


@pytest.mark.parametrize("kind", ["captured", "eager"])
def test_steps_planned_behind_a_busy_stream_keep_their_own_slots(kind, kernel, monkeypatch):
    """Ten steps planned while the first one's copies still wait on the GPU, more than the pinned memory's three
    segments of three hold: each step's list is its own. Every other captured one has its last plan's lengths, and
    copies only its slots."""
    attn, rng = _two_banks().resources["attn_swa"], np.random.default_rng(3)
    sizes = list(range(64, 54, -1))
    attn._stager = PinnedStager(torch.int32, numel=3 * 64 * WINDOW, depth=3)
    if kind == "captured":
        plans = [attn._cg_wrapper(SlotLease(0, BucketKey("decode", n, n)), "main", n) for n in sizes]
    else:
        plans = [attn._eager_wrapper("main", 0)] * len(sizes)

    def plan_steps(stream=None) -> list[bool]:
        """Plan each step and check its list once all are planned; per step, whether ``stream`` was still busy."""
        got, want, busy = [], [], []
        for i, (n, plan) in enumerate(zip(sizes, plans, strict=True)):
            kv_lens = np.full(n, WINDOW + 40) if i % 2 else rng.integers(1, 2 * WINDOW, n)
            qo, indptr, pages, _ = step = _index_arrays(kv_lens, rng)
            plan.plan(*step)
            busy.append(stream is not None and not stream.query())
            want.append(window_slots(qo.numpy(), indptr.numpy(), pages.numpy(), kv_lens, PAGE, WINDOW,
                                     packed=kernel == "flashinfer")[1])
            if kernel == "trtllm":
                indices = plan._sparse._slots.view(-1)
            else:
                indices = plan._sparse.indices if kind == "captured" else plan._sparse.chunks[0].wrapper._kv_indices_buf
            got.append(indices[:len(want[-1])].clone())
            if kind == "eager" and kernel == "flashinfer":
                plan._sparse._ran.record()  # as a layer's run does: the set's next plan waits for the read
        for n, a, b in zip(sizes, got, want, strict=True):
            assert np.array_equal(a.cpu().numpy(), b), f"the step of {n} rows reads another's slots"
        return busy

    plan_steps()  # what the plans allocate is there, so the ones below wait for nothing but the pinned memory
    planned, flashinfer_plan = [], sparse_mla._plan
    monkeypatch.setattr(sparse_mla, "_plan", lambda *args: (planned.append(len(args[3])), flashinfer_plan(*args)))
    torch.cuda.synchronize()
    # the stream the slots are copied on
    own = kind == "eager" and kernel == "flashinfer"
    stream = attn._eager_sparse._stream if own else torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000_000)
    busy = plan_steps(stream)
    assert all(busy[:5]), "the copies were done: nothing was in flight to overwrite"
    # TRT-LLM's kernel has no plan to make
    assert planned == ([] if kernel == "trtllm" else sizes[::2] if kind == "captured" else sizes)


def test_a_windowed_row_comes_back_from_the_host_as_it_left():
    run = _two_banks(offload_pages=64)
    _prefill(run, a=300)
    for _ in range(30):
        run.step([("a", 1)])
    kv, before = run.resources["swa"], run.swa_stream("a").released
    assert before and kv.offload("a") == len(kv._cpu_pool.offloaded["a"]["main"].groups[0].page_indices)
    assert kv.is_offloaded("a") and kv.reload("a")
    assert run.swa_stream("a").released == before
    for _ in range(130):
        assert run.bf16_error(*run.step([("a", 1)])) < 1
    assert run.swa_stream("a").released > before
