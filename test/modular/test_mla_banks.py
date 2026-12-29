"""Two MLA reads merged by their log-sum-exp are one softmax over the two banks' keys, concatenated.

The banks stand for a looped layer's: its first cycle's latents at the positions each query picked, and its second
cycle's own latents over a window. A position both hold has a latent in each and counts twice, so the merge must not
drop either. The kernels are test_mla_banks_gpu.py's."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAWrapper
from mstar.engine.resources.dsa import sparse_mla
from mstar.utils.mla_banks import merge_mla_banks

HEADS, RANK, KPE, PAGE, SCALE = 4, 32, 8, 8, 0.3
SEQ, WINDOW, TOPK = 40, 8, 12


def _banks(seed: int):
    """``SEQ`` queries over two banks: ``picks[t]``, up to ``TOPK`` positions at most t of the first, which always hold
    t itself, and the last ``WINDOW`` positions of the second."""
    gen = torch.Generator().manual_seed(seed)
    pages = -(-SEQ // PAGE)
    first, second = (torch.randn(pages, PAGE, RANK + KPE, generator=gen) for _ in range(2))
    picks = [sorted({t, *torch.randperm(t + 1, generator=gen)[:TOPK - 1].tolist()}) for t in range(SEQ)]
    window = [list(range(max(0, t - WINDOW + 1), t + 1)) for t in range(SEQ)]
    q, q_pe = torch.randn(SEQ, HEADS, RANK, generator=gen), torch.randn(SEQ, HEADS, KPE, generator=gen)
    return first, second, picks, window, q, q_pe


def _slots(rows: list[list[int]]) -> tuple[torch.Tensor, list[int]]:
    slots = torch.full((len(rows), max(map(len, rows))), -1, dtype=torch.int32)
    for r, row in enumerate(rows):
        slots[r, :len(row)] = torch.tensor(row)
    return slots, [len(row) for row in rows]


def _read(latent, rows, q, q_pe):
    slots, lens = _slots(rows)
    return sparse_mla.reference(q, q_pe, latent, slots, lens, SCALE, return_lse=True)


def _concatenated(first, second, picks, window, q, q_pe) -> torch.Tensor:
    """One fp64 softmax a query over the first bank's rows then the second's."""
    a, b = (bank.view(-1, RANK + KPE).double() for bank in (first, second))
    query, out = torch.cat([q, q_pe], -1).double(), []
    for t in range(len(picks)):
        keys = torch.cat([a[picks[t]], b[window[t]]])
        out.append(((query[t] @ keys.T) * SCALE).softmax(-1) @ keys[:, :RANK])
    return torch.stack(out).float()


def test_the_merge_is_one_softmax_over_both_banks_with_overlaps_twice():
    first, second, picks, window, q, q_pe = _banks(0)
    assert all(set(p) & set(w) for p, w in zip(picks, window, strict=True)), "every query's banks must overlap"
    merged = merge_mla_banks(*_read(first, picks, q, q_pe), *_read(second, window, q, q_pe))
    want = _concatenated(first, second, picks, window, q, q_pe)
    assert (merged - want).abs().max() < 2e-6

    # the control: a position's second copy dropped from either bank gives another answer
    for banks in (([sorted(set(p) - set(w)) for p, w in zip(picks, window, strict=True)], window),
                  (picks, [sorted(set(w) - set(p)) for p, w in zip(picks, window, strict=True)])):
        once = _concatenated(first, second, *banks, q, q_pe)
        assert (once - want).abs().max() > 0.1, "de-duplicated banks should not pass for the concatenation"


def test_a_position_with_one_latent_in_both_banks_still_counts_twice():
    first, _, picks, window, q, q_pe = _banks(1)
    merged = merge_mla_banks(*_read(first, picks, q, q_pe), *_read(first, window, q, q_pe))
    want = _concatenated(first, first, picks, window, q, q_pe)
    union = [sorted({*p, *w}) for p, w in zip(picks, window, strict=True)]
    once = sparse_mla.reference(q, q_pe, first, *_slots(union), SCALE)
    assert (merged - want).abs().max() < 2e-6
    assert (once - want).abs().max() > 0.05, "a union of the banks should not pass for their concatenation"


def test_a_dense_bank_merges_with_a_sparse_one():
    """While no query reaches more than it picks, the first bank is read by the dense plan, whose fallback gives the
    same log-sum-exp."""
    first, second, _, window, q, q_pe = _banks(2)
    dense = FlashInferMLAWrapper(None, HEADS, RANK, KPE, PAGE, SCALE, device=torch.device("cpu"))
    pages = first.shape[0]
    dense.plan(torch.tensor([0, SEQ]), torch.tensor([0, pages]), torch.arange(pages),
               torch.tensor([SEQ - (pages - 1) * PAGE]), causal=True, dtype=torch.float32)
    causal = [list(range(t + 1)) for t in range(SEQ)]
    out, lse = dense.run(q, q_pe, first, return_lse=True)
    ref_out, ref_lse = _read(first, causal, q, q_pe)
    assert (out - ref_out).abs().max() < 2e-6 and (lse - ref_lse).abs().max() < 1e-5
    merged = merge_mla_banks(out, lse, *_read(second, window, q, q_pe))
    assert (merged - _concatenated(first, second, causal, window, q, q_pe)).abs().max() < 2e-6


def test_the_reference_s_lse_is_natural_and_fp32():
    first, _, picks, _, q, q_pe = _banks(3)
    slots, lens = _slots(picks)
    out, lse = sparse_mla.reference(q.bfloat16(), q_pe.bfloat16(), first, slots, lens, SCALE, return_lse=True)
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    keys = first.view(-1, RANK + KPE)[picks[5]]
    query = torch.cat([q.bfloat16()[5], q_pe.bfloat16()[5]], -1).float()
    assert torch.allclose(lse[5], ((query @ keys.T) * SCALE).exp().sum(-1).log(), atol=1e-5)
    assert torch.equal(out, sparse_mla.reference(q.bfloat16(), q_pe.bfloat16(), first, slots, lens, SCALE))


@pytest.mark.parametrize("empty", [float("-inf"), float("inf")])
def test_an_empty_bank_weighs_nothing(empty):
    """A kernel leaves an empty row unwritten, so its values may be NaN, and marks it with an infinite LSE."""
    out, lse = torch.randn(3, HEADS, RANK), torch.randn(3, HEADS)
    junk, none = torch.full_like(out, float("nan")), torch.full_like(lse, empty)
    assert torch.equal(merge_mla_banks(out, lse, junk, none), out)
    assert torch.equal(merge_mla_banks(junk, none, out, lse), out)
    for other in (none, -none):
        assert not merge_mla_banks(junk, none, junk, other).any(), "no keys in either bank should be zeros"


def test_a_row_of_no_slots_reads_as_an_empty_bank():
    first, _, _, _, q, q_pe = _banks(4)
    out, lse = sparse_mla.reference(q[:2], q_pe[:2], first, torch.full((2, 3), -1, dtype=torch.int32), [0, 0], SCALE,
                                    return_lse=True)
    assert torch.isneginf(lse).all() and not out.any()


def test_the_merge_keeps_its_scale_and_dtype():
    """LSEs far past exp's range, whose difference alone matters, and a bf16 result from fp32 math."""
    a, b = torch.randn(2, HEADS, RANK), torch.randn(2, HEADS, RANK)
    lse_a = torch.full((2, HEADS), 500.0)
    merged = merge_mla_banks(a, lse_a, b, lse_a + torch.tensor(3.0).log())
    assert torch.allclose(merged, 0.25 * a + 0.75 * b, atol=1e-4)
    a, b = a.bfloat16(), b.bfloat16()
    got = merge_mla_banks(a, lse_a, b, lse_a)
    assert got.dtype == torch.bfloat16 and torch.equal(got, ((a.float() + b.float()) / 2).bfloat16())
    with pytest.raises(ValueError, match="with LSEs of"):
        merge_mla_banks(a, lse_a[:, :1], b, lse_a)
