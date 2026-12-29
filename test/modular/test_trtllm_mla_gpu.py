"""TRT-LLM's sparse MLA on Blackwell against an fp32 reference and FlashInfer's kernel, at GLM-5.4's latent dims: eager
and replayed from CUDA graphs with each step's lengths, slots and cache, with the log-sum-exp two banks merge by."""
import pytest
import torch

from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.dsa import sparse_mla, trtllm_mla
from mstar.utils.h2d import PinnedStager
from mstar.utils.mla_banks import merge_mla_banks

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

DEV, PAGE, SCALE = torch.device("cuda", 0), 128, 256 ** -0.5
RANK, ROPE = trtllm_mla.RANK, trtllm_mla.ROPE
if (why := trtllm_mla.refusal(DEV, 8, RANK, ROPE, PAGE)) is not None:
    pytest.skip(f"TRT-LLM's sparse MLA: {why}", allow_module_level=True)

FP8 = torch.float8_e4m3fn
# relative L2 from the fp32 reference, and the most a log-sum-exp is off, by the dtype the queries and latents take
BARS, LSE_BARS = {torch.bfloat16: 3e-3, FP8: 4.5e-2}, {torch.bfloat16: 2e-3, FP8: 6e-2}
BAR = BARS[torch.bfloat16]
DTYPES = pytest.mark.parametrize("dtype", BARS, ids=str)


def _case(rows: int, width: int, heads: int = 8, entries: int = 8192, seed: int = 0, lens=None):
    """A cache, and per row its query, its slots and how many it attends: any number up to ``width`` by default. The
    places past them hold a slot too, which nothing may read."""
    gen = torch.Generator(DEV).manual_seed(seed)
    latent = (torch.randn(entries // PAGE, PAGE, RANK + ROPE, generator=gen, device=DEV) * 0.5).bfloat16()
    q = (torch.randn(rows, heads, RANK + ROPE, generator=gen, device=DEV) * 0.5).bfloat16()
    slots = torch.stack([torch.randperm(entries, generator=gen, device=DEV)[:width] for _ in range(rows)]).int()
    if lens is None:
        lens = torch.randint(1, width + 1, (rows,), generator=gen, device=DEV).tolist()
    return latent, q[..., :RANK].contiguous(), q[..., RANK:].contiguous(), slots, lens


def _fp8(latent):
    """The bf16 cache as an fp8 pool stores it, NaN where nothing attends as well."""
    return latent.float().clamp(-448, 448).to(FP8)


def _reference(latent, q_nope, q_pe, slots, lens):
    return sparse_mla.reference(q_nope.float(), q_pe.float(), latent.float(), slots, lens, SCALE, True)


def _error(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.float() - want).norm() / want.norm())


def _pool(size_mb: int = 128) -> Workspace:
    return Workspace(torch.empty(size_mb << 20, dtype=torch.uint8, device=DEV), "dsa")


def _graph_plan(rows, width, heads=8, pool=None, slots=None):
    return trtllm_mla.TrtllmGraphPlan(
        rows, width, heads, SCALE, pool or _pool(), PinnedStager(torch.int32), slots)


def _plan(plan, lens, heads=8, **kwargs):
    plan.plan(lens, heads, RANK, ROPE, SCALE, **kwargs)


@DTYPES
@pytest.mark.parametrize("width", [2048, 128])
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_the_kernels_load(heads, width, dtype):
    assert trtllm_mla._load_error(DEV, heads, width, dtype) is None


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("width", [2048, 128, 100])
@pytest.mark.parametrize("rows", [1, 2, 16, 40, 300])
def test_an_eager_plan_matches_the_reference_and_flashinfer_s_kernel(rows, width, heads):
    case = latent, q_nope, q_pe, slots, lens = _case(rows, width, heads, seed=rows)
    want, want_lse = _reference(*case)
    geometry = width, heads, RANK, ROPE, SCALE
    ours = trtllm_mla.TrtllmEagerPlans(_pool(), PinnedStager(torch.int32)).plan(lens, *geometry)
    out, lse = ours.attend(q_nope, q_pe, latent, slots, return_lse=True)
    fa, fa_lse = sparse_mla.EagerSparsePlans(_pool()).plan(lens, *geometry).attend(
        q_nope, q_pe, latent, slots, return_lse=True)
    lse_off = [float((each - want_lse).abs().max()) for each in (lse, fa_lse)]
    print(f"\nrows {rows} width {width} heads {heads}: from fp32 {_error(out, want):.4f}, FlashInfer's "
          f"{_error(fa, want):.4f}, apart {_error(out, fa.float()):.4f}, lse {lse_off[0]:.1e} {lse_off[1]:.1e}")
    assert _error(out, want) < BAR
    assert lse.dtype == torch.float32 and (lse - want_lse).abs().max() < 2e-3
    # the read without a log-sum-exp is the same one
    assert torch.equal(ours.attend(q_nope, q_pe, latent, slots), out)


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("width", [2048, 100])
@pytest.mark.parametrize("rows", [1, 2, 16, 40, 300])
def test_an_fp8_cache_is_attended_as_its_rounding_allows(rows, width, heads):
    """The output is bf16, within the rounding of e4m3's 3 mantissa bits, and what it rounds is the queries, the
    latents and the softmax's weights before their sum divides them. A short row's weights are rounded against the row's
    largest, which torch does here to the kernel's own output; a long one's against the largest so far. The log-sum-exp
    two banks merge by is over the scores before that last rounding."""
    latent, q_nope, q_pe, slots, lens = case = _case(rows, width, heads, seed=rows)
    plan = trtllm_mla.TrtllmEagerPlans(_pool(), PinnedStager(torch.int32)).plan(
        lens, width, heads, RANK, ROPE, SCALE)
    out, lse = plan.attend(q_nope, q_pe, _fp8(latent), slots, return_lse=True)
    want, want_lse = _reference(*case)
    print(f"\nrows {rows} width {width} heads {heads}: from fp32 {_error(out, want):.4f}, "
          f"lse {float((lse - want_lse).abs().max()):.1e}")
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    assert _error(out, want) < BARS[FP8] and (lse - want_lse).abs().max() < LSE_BARS[FP8]
    assert torch.equal(plan.attend(q_nope, q_pe, _fp8(latent), slots), out)
    if width == 100:
        flat, want = _fp8(latent).float().view(-1, RANK + ROPE), []
        query = _fp8(torch.cat([q_nope, q_pe], -1)).float()
        for row, n in enumerate(lens):
            picked = flat[slots[row, :n].long()]
            scores = query[row] @ picked.T * SCALE
            weights = (scores - scores.amax(-1, keepdim=True)).exp()
            want.append(_fp8(weights * 448).float() / 448 @ picked[:, :RANK] / weights.sum(-1, keepdim=True))
        assert _error(out, torch.stack(want)) < 5e-3


@DTYPES
@pytest.mark.parametrize("width", [2048, 128])
@pytest.mark.parametrize("rows", [1, 16, 32])
def test_a_graph_replays_each_step_s_lengths_slots_and_cache(rows, width, dtype):
    pool = _pool()
    plan = _graph_plan(rows, width, pool=pool)
    stored = _fp8 if dtype == FP8 else torch.Tensor.clone
    held = _case(rows, width, seed=1)
    held = (stored(held[0]), *held[1:])
    _plan(plan, held[4])
    plan.attend(*held[1:3], held[0], held[3], return_lse=True)
    torch.cuda.synchronize()
    pool.seal()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = plan.attend(*held[1:3], held[0], held[3], return_lse=True)
    # every row full, as past the picks; each at one slot, as at a prompt's start; and any lengths
    for seed, lens in ((2, [width] * rows), (3, [1] * rows), (4, None), (5, None)):
        case = _case(rows, width, seed=seed, lens=lens)
        for buffer, new in zip(held[:4], (stored(case[0]), *case[1:4]), strict=True):
            buffer.copy_(new)
        _plan(plan, case[4])
        graph.replay()
        want, want_lse = _reference(*case)
        assert _error(out, want) < BARS[dtype] and (lse - want_lse).abs().max() < LSE_BARS[dtype]


def test_a_large_lse_read_splits_over_a_small_workspace_and_never_needs_it_clear():
    """8192 rows' log-sum-exps don't fit the 128 MiB a DSA workspace starts at beside the partials. What the workspace
    held before doesn't matter."""
    pool = _pool()
    pool.tensor.random_(0, 255)
    case = latent, q_nope, q_pe, slots, lens = _case(8192, 128, seed=6)
    plan = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32)).plan(lens, 128, 8, RANK, ROPE, SCALE)
    assert plan._lse_rows < 8192
    out, lse = plan.attend(q_nope, q_pe, latent, slots, return_lse=True)
    want, want_lse = _reference(*case)
    assert _error(out, want) < BAR and (lse - want_lse).abs().max() < 2e-3
    assert torch.equal(plan.attend(q_nope, q_pe, latent, slots), out)


def test_the_graphs_of_two_resources_run_at_once():
    """Steps on two streams, each graph with counters and a workspace of its own: neither disturbs the other's rows."""
    rows, width, steps = 16, 2048, []
    for slot in (0, 1):
        plan, case = _graph_plan(rows, width, pool=_pool()), _case(rows, width, seed=20 + slot)
        _plan(plan, case[4])
        plan.attend(*case[1:3], case[0], case[3], return_lse=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(64):
                out, lse = plan.attend(*case[1:3], case[0], case[3], return_lse=True)
        # the case too, which the graph reads
        steps.append((graph, out, lse, _reference(*case), plan, case))
    assert steps[0][4]._counters.data_ptr() != steps[1][4]._counters.data_ptr()
    assert steps[0][4]._workspace.tensor.data_ptr() != steps[1][4]._workspace.tensor.data_ptr()
    streams = [torch.cuda.Stream(DEV) for _ in steps]
    torch.cuda.synchronize()
    for _ in range(20):
        for stream, (graph, *_) in zip(streams, steps, strict=True):
            with torch.cuda.stream(stream):
                graph.replay()
    torch.cuda.synchronize()
    for _, out, lse, (want, want_lse), plan, _ in steps:
        assert _error(out, want) < BAR and (lse - want_lse).abs().max() < 2e-3
        assert not plan._counters.any()


@pytest.mark.parametrize("captured", [False, True])
def test_two_banks_merge_to_one_softmax(captured):
    """The picks of one bank and a window of another, whose slots come with the plan, merged by their log-sum-exps. Each
    bank rounds to bf16 before the merge does again, so FlashInfer's kernel through the same merge sets the bar."""
    rows, widths, pool, parts, keys = 12, (2048, 128), _pool(), [], []
    _, q_nope, q_pe, _, _ = _case(rows, 128, seed=30)
    for bank, width in enumerate(widths):
        latent, _, _, slots, lens = _case(rows, width, seed=31 + bank)
        keys.append((latent, slots, lens))
        packed = None if not bank else slots.cpu().pin_memory().numpy().reshape(-1)
        given = slots if packed is None else None
        if captured:
            room = torch.zeros(rows * width, dtype=torch.int32, device=DEV)
            plan = _graph_plan(rows, width, pool=pool, slots=room)
            _plan(plan, lens, packed=packed)
        else:
            plan = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32)).plan(
                lens, width, 8, RANK, ROPE, SCALE, packed=packed)
        parts.append((plan, latent, given))

    def forward():
        return merge_mla_banks(*(each for plan, latent, given in parts
                                 for each in plan.attend(q_nope, q_pe, latent, given, return_lse=True)))

    got = forward()
    if captured:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = forward()
        graph.replay()
    query, want = torch.cat([q_nope, q_pe], -1).float(), []
    for r in range(rows):
        held = torch.cat([
            latent.view(-1, RANK + ROPE)[slots[r, :lens[r]].long()].float() for latent, slots, lens in keys])
        want.append((query[r] @ held.T * SCALE).softmax(-1) @ held[:, :RANK])
    fa = merge_mla_banks(*(each for latent, slots, lens in keys for each in sparse_mla.EagerSparsePlans(_pool()).plan(
        lens, slots.shape[1], 8, RANK, ROPE, SCALE).attend(q_nope, q_pe, latent, slots, return_lse=True)))
    ours, theirs = (_error(each, torch.stack(want)) for each in (got, fa))
    print(f"\nmerged, captured={captured}: from fp32 {ours:.5f}, FlashInfer's {theirs:.5f}")
    assert ours < 1.05 * theirs and theirs < 4e-3


@pytest.mark.parametrize("width", [128, 2048])
@pytest.mark.parametrize("rows", [1, 16, 64])
@pytest.mark.parametrize("captured", [False, True])
def test_poisoned_inactive_slots_do_not_propagate_nan(rows, width, captured):
    """Unused KV slots filled with NaN must not contaminate outputs or LSE on Blackwell when inactive
    tail entries of ``slots`` past ``seq_lens`` are ``-1`` (the DSA and ``window_slots`` contract)."""
    latent, q_nope, q_pe, slots, lens = _case(rows, width, heads=8, entries=16384, seed=99)
    # Keep only active slots clean; poison every other slot in the KV pool with NaN.
    flat = latent.view(-1, RANK + ROPE)
    active = torch.zeros(flat.shape[0], dtype=torch.bool, device=DEV)
    for r, length in enumerate(lens):
        active[slots[r, :length].long()] = True
    assert (~active).any()
    flat[~active] = float("nan")
    # Pad inactive tail entries with -1 (matches flashinfer top_k_page_table_transform and window_slots).
    for r, length in enumerate(lens):
        if length < width:
            slots[r, length:] = -1

    want, want_lse = _reference(latent, q_nope, q_pe, slots, lens)
    assert torch.isfinite(want).all() and torch.isfinite(want_lse).all()

    pool = _pool()
    if captured:
        plan = _graph_plan(rows, width, pool=pool)
        _plan(plan, lens)
        plan.attend(q_nope, q_pe, latent, slots, return_lse=True)
        torch.cuda.synchronize()
        pool.seal()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, lse = plan.attend(q_nope, q_pe, latent, slots, return_lse=True)
        graph.replay()
    else:
        eager = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32), heads=8)
        pool.seal()
        plan = eager.plan(lens, width, 8, RANK, ROPE, SCALE)
        out, lse = plan.attend(q_nope, q_pe, latent, slots, return_lse=True)

    assert torch.isfinite(out).all(), "NaN propagated from poisoned inactive slots into output"
    assert torch.isfinite(lse).all(), "NaN propagated from poisoned inactive slots into LSE"
    assert _error(out, want) < BAR and (lse - want_lse).abs().max() < 2e-3
