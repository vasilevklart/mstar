"""The two-bank MLA read on CUDA: each FlashInfer plan's log-sum-exp and ``merge_mla_banks``' kernel against one fp32
softmax over the concatenated banks, eager and replayed from a CUDA graph. GLM-5.4's latent dims."""
import pytest
import torch

from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAWrapper
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.dsa import sparse_mla
from mstar.utils.mla_banks import _merge_torch, merge_mla_banks

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

CKV, KPE, HEADS, PAGE, PAGES, SCALE = 512, 64, 8, 128, 40, 256 ** -0.5
WIDTHS = (2048, 128)  # the picks of one bank, the window of the other
TOL = 2e-3  # bf16 latents and queries against fp32 math over them; a mean over 2176 keys is about 0.01
DEV = torch.device("cuda")


def _case(rows: int, seed: int):
    """Per bank its latents, slots and lengths, whose rows share slots: every overlap is attended twice."""
    gen = torch.Generator().manual_seed(seed)
    q = (torch.randn(rows, HEADS, CKV, generator=gen)).bfloat16().to(DEV)
    q_pe = torch.randn(rows, HEADS, KPE, generator=gen).bfloat16().to(DEV)
    last = torch.randint(1, PAGES * PAGE, (rows,), generator=gen)
    banks = []
    for width in WIDTHS:
        latent = (torch.randn(PAGES, PAGE, CKV + KPE, generator=gen) * 0.5).bfloat16().to(DEV)
        lens = (last + 1).clamp_max(width).tolist()
        slots = torch.full((rows, width), -1, dtype=torch.int32)
        for r, n in enumerate(lens):
            picked = (torch.randperm(int(last[r]) + 1, generator=gen)[:n] if width == WIDTHS[0]
                      else torch.arange(int(last[r]) + 1 - n, int(last[r]) + 1))
            slots[r, :n] = picked.int()
        banks.append((latent, slots.to(DEV), lens))
    return q, q_pe, banks


def _concatenated(q, q_pe, banks) -> torch.Tensor:
    query, out = torch.cat([q, q_pe], -1).float(), []
    for r in range(q.shape[0]):
        keys = torch.cat([latent.view(-1, CKV + KPE)[slots[r, :lens[r]].long()].float()
                          for latent, slots, lens in banks])
        out.append(((query[r] @ keys.T) * SCALE).softmax(-1) @ keys[:, :CKV])
    return torch.stack(out)


def _pool() -> Workspace:
    return Workspace(torch.empty(128 << 20, dtype=torch.uint8, device=DEV), "banks")


@pytest.mark.parametrize("max_rows", [8192, 5])  # one launch; row chunks of 5
def test_eager_plans_return_the_natural_lse_and_merge_to_one_softmax(max_rows, monkeypatch):
    monkeypatch.setattr(sparse_mla, "MAX_ROWS", max_rows)
    q, q_pe, banks = _case(12, seed=1)
    parts = []
    for (latent, slots, lens), width in zip(banks, WIDTHS, strict=True):
        plan = sparse_mla.EagerSparsePlans(_pool()).plan(lens, width, HEADS, CKV, KPE, SCALE)
        out, lse = plan.attend(q, q_pe, latent, slots, return_lse=True)
        ref_out, ref_lse = sparse_mla.reference(q.float(), q_pe.float(), latent.float(), slots, lens, SCALE, True)
        assert lse.dtype == torch.float32
        torch.testing.assert_close(lse, ref_lse, rtol=0, atol=2e-3)
        torch.testing.assert_close(out.float(), ref_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out, plan.attend(q, q_pe, latent, slots), rtol=0, atol=0)
        parts += [out, lse]
    want = _concatenated(q, q_pe, banks)
    diff = (merge_mla_banks(*parts).float() - want).abs().max().item()
    alone = [(parts[i].float() - want).abs().max().item() for i in (0, 2)]
    print(f"\neager merged max abs diff {diff:.2e}, the banks alone {alone[0]:.2e} {alone[1]:.2e}")
    assert diff < TOL
    # the control: neither bank passes for the two
    assert min(alone) > 3 * TOL


def test_captured_plans_and_the_merge_replay_each_steps_lengths():
    rows, pool = 5, _pool()
    plans = [sparse_mla.SparseGraphPlan(rows, width, pool) for width in WIDTHS]
    q = torch.zeros(rows, HEADS, CKV, dtype=torch.bfloat16, device=DEV)
    q_pe = torch.zeros(rows, HEADS, KPE, dtype=torch.bfloat16, device=DEV)
    latents = [torch.zeros(PAGES, PAGE, CKV + KPE, dtype=torch.bfloat16, device=DEV) for _ in WIDTHS]
    slots = [torch.zeros(rows, width, dtype=torch.int32, device=DEV) for width in WIDTHS]

    def forward():
        parts = [plan.attend(q, q_pe, latent, picked, return_lse=True)
                 for plan, latent, picked in zip(plans, latents, slots, strict=True)]
        return merge_mla_banks(*parts[0], *parts[1])

    for plan in plans:
        plan.plan([1] * rows, HEADS, CKV, KPE, SCALE)
    forward()  # warm up before capture
    torch.cuda.synchronize()
    pool.seal()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        merged = forward()
    for seed in (3, 4, 5):
        new_q, new_pe, banks = _case(rows, seed)
        q.copy_(new_q)
        q_pe.copy_(new_pe)
        for i, (latent, picked, lens) in enumerate(banks):
            latents[i].copy_(latent)
            slots[i].copy_(picked)
            plans[i].plan(lens, HEADS, CKV, KPE, SCALE)
        graph.replay()
        diff = (merged.float() - _concatenated(new_q, new_pe, banks)).abs().max().item()
        print(f"\nreplayed merged max abs diff {diff:.2e}")
        assert diff < TOL


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dim", [512, 100])
def test_the_merge_kernel_is_the_torch_merge(dtype, dim):
    gen = torch.Generator(DEV).manual_seed(0)
    # head-sliced banks, as strided as a caller may hand them
    a, b = (torch.randn(6, 2 * HEADS, dim, generator=gen, device=DEV).to(dtype)[:, ::2] for _ in range(2))
    lse_a, lse_b = (torch.randn(HEADS, 6, generator=gen, device=DEV).mul(40).t() for _ in range(2))
    lse_a, lse_b = lse_a.clone(), lse_b.contiguous()
    lse_a[0], lse_b[1] = float("-inf"), float("inf")
    lse_a[2] = lse_b[2] = float("-inf")
    a[0], b[1], a[2] = float("nan"), float("nan"), float("inf")
    got = merge_mla_banks(a, lse_a, b, lse_b)
    assert got.dtype == dtype and got.is_contiguous()
    assert torch.equal(got[0], b[0]) and torch.equal(got[1], a[1]) and not got[2].any()
    # exp and the division round their own way in each: fp32's last bits, or bf16's last after rounding
    tol = 1e-6 if dtype == torch.float32 else 2 ** -7
    torch.testing.assert_close(got, _merge_torch(a, lse_a, b, lse_b), rtol=tol, atol=1e-6)


def _is_empty(lse: torch.Tensor) -> bool:
    """Whether every head of these rows reads as a bank of no keys."""
    return bool(lse.isinf().all())


@pytest.mark.parametrize("captured", [False, True])
def test_a_row_of_no_keys_comes_back_empty_and_weighs_nothing(captured):
    """What FlashInfer's sparse plan writes for a row of length 0, beside rows that hold keys, and its merge with
    another bank: the other bank's row to the bit."""
    rows, width, pool = 4, WIDTHS[1], _pool()
    q, q_pe, (_, (latent, slots, lens)) = _case(rows, seed=6)
    lens = [lens[0], 0, lens[2], 0]
    if captured:
        plan = sparse_mla.SparseGraphPlan(rows, width, pool)
        plan.plan(lens, HEADS, CKV, KPE, SCALE)
    else:
        plan = sparse_mla.EagerSparsePlans(pool).plan(lens, width, HEADS, CKV, KPE, SCALE)
    out, lse = plan.attend(q, q_pe, latent, slots, return_lse=True)
    print(f"\nsparse captured={captured}: empty rows' lse {lse[1].unique().tolist()} {lse[3].unique().tolist()}, "
          f"|out| max {out[1].float().abs().max().item()} {out[3].float().abs().max().item()}")
    assert _is_empty(lse[[1, 3]]) and lse[[0, 2]].isfinite().all()
    other, other_lse = torch.randn_like(out), torch.randn_like(lse)
    for merged in (merge_mla_banks(out, lse, other, other_lse), merge_mla_banks(other, other_lse, out, lse)):
        assert torch.equal(merged[[1, 3]], other[[1, 3]]) and merged.isfinite().all()


@pytest.mark.parametrize("captured", [False, True])
def test_a_dense_plan_s_empty_and_padding_rows_merge_as_empty(captured):
    """The dense plan's row of length 0, and the query rows past the plan's under a capture, which its tail row holds
    over no keys (`FlashInferMLAWrapper._with_tail_row`)."""
    pool, counts = _pool(), [3, 2, 1]
    q, q_pe, ((latent, _, _), _) = _case(8, seed=7)
    kwargs = {"batch_size": 3, "max_num_pages": PAGES, "use_cuda_graph": True} if captured else {}
    wrapper = FlashInferMLAWrapper(pool, HEADS, CKV, KPE, PAGE, SCALE, device=DEV, **kwargs)

    def plan(counts, pages, last):
        wrapper.plan(torch.tensor([0, *counts]).cumsum(0), torch.tensor([0, *pages]).cumsum(0),
                     torch.arange(sum(pages)), torch.tensor(last))

    if captured:
        plan([3, 3, 2], [2, 2, 1], [9, 9, 9])  # the capture's own plan, of all 8 query rows
    plan(counts, [2, 0, 1], [9, PAGE, 5])  # row 1 holds no page
    tokens = 8 if captured else sum(counts)
    out, lse = wrapper.run(q[:tokens], q_pe[:tokens], latent, return_lse=True)
    empty = [3, 4, *range(6, tokens)]
    print(f"\ndense captured={captured}: empty and padding rows' lse {lse[empty].unique().tolist()}, "
          f"|out| max {out[empty].float().abs().max().item()}")
    assert lse[[0, 1, 2, 5]].isfinite().all()
    assert _is_empty(lse[empty])
    other, other_lse = torch.randn_like(out), torch.randn_like(lse)
    assert torch.equal(merge_mla_banks(out, lse, other, other_lse)[empty], other[empty])


@pytest.mark.parametrize("empty", [float("-inf"), float("inf")])
def test_the_kernel_drops_an_empty_bank_of_either_sign(empty):
    gen = torch.Generator(DEV).manual_seed(1)
    out = torch.randn(3, HEADS, CKV, generator=gen, device=DEV).bfloat16()
    lse = torch.randn(3, HEADS, generator=gen, device=DEV)
    junk, none = torch.full_like(out, float("nan")), torch.full_like(lse, empty)
    for merge in (merge_mla_banks, _merge_torch):
        assert torch.equal(merge(out, lse, junk, none), out) and torch.equal(merge(junk, none, out, lse), out)
        for other in (none, -none):
            assert not merge(junk, none, junk, other).any(), "no keys in either bank should be zeros"
