"""A captured wrapper's later plans call FlashInfer's planner directly; they
must leave the wrapper as FlashInfer's own plan does and attend the same.

These are what checks a FlashInfer version for the direct path: run them on
the platform's GPU before changing its version in
``DIRECT_PLAN_FLASHINFER_VERSIONS``."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

pytest.importorskip("flashinfer")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from test_ragged_attention_cpu import _assert_same_planner_args  # noqa: E402

from mstar.engine.resources.attn import wrappers  # noqa: E402
from mstar.engine.resources.attn.workspace import Workspace  # noqa: E402
from mstar.engine.resources.attn.wrappers import FlashInferDecodeWrapper  # noqa: E402
from mstar.platforms import current_platform  # noqa: E402

PAGE, BS, QO, KV, HD, PAGES = 16, 8, 8, 2, 128, 512

_WORKSPACES = ("_float_workspace_buffer", "_int_workspace_buffer", "_pin_memory_int_workspace_buffer")


def _record_planner(monkeypatch, full, direct):
    """From here on, each call FlashInfer's planner gets from the two wrappers,
    as the planner took it: tensors copied, each wrapper's workspaces by name."""
    a, b = full.attn_wrapper, direct.attn_wrapper
    module = a._cached_module
    assert b._cached_module is module, "both wrappers plan with one FlashInfer module"
    names = {id(getattr(w, n)): n for w in (a, b) for n in _WORKSPACES}
    calls, plan = [], module.plan

    def record(*args):
        calls.append(tuple(names.get(id(x)) or (x.clone() if isinstance(x, torch.Tensor) else x) for x in args))
        return plan(*args)

    monkeypatch.setattr(module, "plan", record)
    return calls


def _full_plans(monkeypatch, wrapper):
    """From here on, one entry per call of the wrapper's FlashInfer ``plan()``."""
    calls, plan = [], wrapper.attn_wrapper.plan
    monkeypatch.setattr(wrapper.attn_wrapper, "plan", lambda *a, **k: calls.append(1) or plan(*a, **k))
    return calls


def _check_direct_step(calls, direct_full_plans):
    """One step after the first: the full wrapper's planner call, then the
    direct one's, which went around plan()."""
    assert not direct_full_plans, "a captured wrapper's later plans skip FlashInfer's plan()"
    assert len(calls) == 2, f"{len(calls)} planner calls in a step, not one per wrapper"
    _assert_same_planner_args(*calls)
    calls.clear()


def _wrapper(use_tensor_cores=True, qo=QO, kv=KV, backend="auto"):
    ws = Workspace(torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda"), "test")
    return FlashInferDecodeWrapper(
        ws, num_qo_heads=qo, num_kv_heads=kv, head_dim=HD, page_size=PAGE,
        batch_size=BS, max_num_pages=PAGES, device=torch.device("cuda"), accelerator_graph=True,
        use_tensor_cores=use_tensor_cores, backend=backend,
    )


def _batch(rng):
    lens = rng.integers(1, 300, BS)
    npages = (lens + PAGE - 1) // PAGE
    indptr = np.concatenate(([0], np.cumsum(npages))).astype(np.int32)
    indices = rng.permutation(PAGES)[: int(npages.sum())].astype(np.int32)
    last = ((lens - 1) % PAGE + 1).astype(np.int32)
    t = torch.from_numpy
    return dict(paged_kv_indptr=t(indptr), paged_kv_indices=t(indices),
                paged_kv_last_page_len=t(last), kv_lens=t(lens.astype(np.int32)))


@pytest.mark.parametrize("use_tensor_cores,qo,kv,backend", [
    (True, QO, KV, "auto"),
    # a GQA group of 6, which ROCm decodes on tensor cores (`flashinfer_kwargs`)
    (True, 12, KV, "auto"),
    # CUDA-core decode: GQA, and MHA (Whisper), which keeps it for its kernel,
    # under "auto" and under "fa2" (a model that picks fa2 for its prefills)
    (False, QO, KV, "auto"),
    (False, QO, QO, "auto"),
    (False, QO, QO, "fa2"),
])
def test_direct_plan_matches_flashinfer_plan(monkeypatch, use_tensor_cores, qo, kv, backend):
    rng = np.random.default_rng(0)
    full = _wrapper(use_tensor_cores, qo, kv, backend)
    direct = _wrapper(use_tensor_cores, qo, kv, backend)
    cache = torch.randn(PAGES, 2, PAGE, kv, HD, dtype=torch.bfloat16, device="cuda")
    for step in range(12):
        batch = _batch(rng)
        full._direct.drop()  # forget the direct planner: a full FlashInfer plan
        full.plan(dtype=torch.bfloat16, **batch)
        direct.plan(dtype=torch.bfloat16, **batch)
        if step == 0:
            assert direct._direct.args is not None, "this configuration should take the direct path"
            calls, direct_full_plans = _record_planner(monkeypatch, full, direct), _full_plans(monkeypatch, direct)
        else:
            _check_direct_step(calls, direct_full_plans)
        a, b = full.attn_wrapper, direct.attn_wrapper
        assert list(a._plan_info) == list(b._plan_info)
        for name in ("_paged_kv_indptr_buf", "_paged_kv_last_page_len_buf"):
            assert torch.equal(getattr(a, name), getattr(b, name)), name
        n = batch["paged_kv_indices"].shape[0]
        assert torch.equal(a._paged_kv_indices_buf[:n], b._paged_kv_indices_buf[:n])
        q = torch.randn(BS, qo, HD, dtype=torch.bfloat16, device="cuda")
        assert torch.equal(full.run(q, cache), direct.run(q, cache))


def _prefill_wrapper(backend):
    ws = Workspace(torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda"), "test")
    return wrappers.FlashInferPrefillWrapper(
        ws, num_qo_heads=QO, num_kv_heads=KV, head_dim=HD, page_size=PAGE,
        batch_size=BS, max_total_tokens=TOKENS, max_num_pages=PAGES,
        device=torch.device("cuda"), accelerator_graph=True, backend=backend,
    )


TOKENS = 256


SINK = PAGES - 1


def _prefill_batch(rng, short=False):
    """A packed step over every captured query row, or a ``short`` one: fewer
    rows, with the last ones padding, as a captured step shorter than its
    bucket is (zero span, one sink page each)."""
    n_pad = int(rng.integers(1, BS // 2 + 1)) if short else 0
    live = BS - n_pad
    total = int(rng.integers(live, TOKENS - n_pad)) if short else TOKENS
    spans = np.concatenate((rng.multinomial(total - live, np.ones(live) / live) + 1, np.zeros(n_pad, int)))
    lens = np.concatenate((spans[:live] + rng.integers(0, 200, live), np.ones(n_pad, int)))
    npages = (lens + PAGE - 1) // PAGE
    indices = np.concatenate((rng.permutation(SINK)[: int(npages[:live].sum())], np.full(n_pad, SINK)))
    t = lambda x: torch.from_numpy(np.asarray(x, dtype=np.int32))  # noqa: E731
    return dict(
        qo_indptr=t(np.concatenate(([0], np.cumsum(spans)))),
        paged_kv_indptr=t(np.concatenate(([0], np.cumsum(npages)))),
        paged_kv_indices=t(indices),
        paged_kv_last_page_len=t((lens - 1) % PAGE + 1), kv_lens=t(lens),
    )


def _skip_unless_backend_runs(backend):
    if backend == "fa3" and (current_platform.is_rocm() or torch.cuda.get_device_capability()[0] != 9):
        pytest.skip("fa3 runs on Hopper only")


# fa2 is what "auto" resolves to before Hopper; it takes four more planner arguments than fa3,
# which is checked by name on Hopper, whatever "auto" resolves to there. AMD's build resolves
# "auto" to AITER, which has no planner to call directly, or to fa2 where AITER can't run the
# step; M* pins fa2 there (`flashinfer_kwargs`). Non-causal is pi05's and cross attention's
# prefill. Every other step is shorter than the captured rows, which a plan for the step's own
# rows would partition differently (`_pin_row_count`).
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("backend", ["auto", "fa2", "fa3"])
def test_prefill_direct_plan_matches_flashinfer_plan(monkeypatch, backend, causal):
    _skip_unless_backend_runs(backend)
    rng = np.random.default_rng(1)
    full, direct = _prefill_wrapper(backend), _prefill_wrapper(backend)
    cache = torch.randn(PAGES, 2, PAGE, KV, HD, dtype=torch.bfloat16, device="cuda")
    for step in range(12):
        batch = _prefill_batch(rng, short=step % 2 == 1)
        full._direct.drop()  # forget the direct planner: a full FlashInfer plan
        full.plan(causal=causal, dtype=torch.bfloat16, **batch)
        direct.plan(causal=causal, dtype=torch.bfloat16, **batch)
        if step == 0:
            resolved = direct.attn_wrapper._backend
            assert backend in ("auto", resolved), f"{backend!r} resolved to {resolved!r}"
            assert (direct._direct.args is not None) == (resolved in ("fa2", "fa3")), (
                f"{backend!r} resolved to {resolved!r}: the direct path is fa2's and fa3's"
            )
            if not current_platform.is_rocm():
                assert resolved in ("fa2", "fa3"), f"{backend!r} resolved to {resolved!r}: no direct path on CUDA"
            elif direct._direct.args is None:
                pytest.skip(f"{backend!r} resolved to {resolved!r}: no planner to call directly")
            calls, direct_full_plans = _record_planner(monkeypatch, full, direct), _full_plans(monkeypatch, direct)
        else:
            _check_direct_step(calls, direct_full_plans)
        a, b = full.attn_wrapper, direct.attn_wrapper
        assert list(a._plan_info) == list(b._plan_info)
        for name in ("_qo_indptr_buf", "_paged_kv_indptr_buf", "_paged_kv_last_page_len_buf"):
            assert torch.equal(getattr(a, name), getattr(b, name)), name
        # the per-step state FlashInfer's plan keeps (AMD's build keeps no ``_qo_indptr_last``)
        assert getattr(a, "_qo_indptr_last", None) == getattr(b, "_qo_indptr_last", None)
        assert (a._max_q_len, a._max_kv_len) == (b._max_q_len, b._max_kv_len)
        n = batch["paged_kv_indices"].shape[0]
        assert torch.equal(a._paged_kv_indices_buf[:n], b._paged_kv_indices_buf[:n])
        # eager run takes exactly the step's rows (a replay runs the bucket's)
        q = torch.randn(int(batch["qo_indptr"][-1]), QO, HD, dtype=torch.bfloat16, device="cuda")
        assert torch.equal(full.run(q, cache), direct.run(q, cache))


@pytest.mark.parametrize("backend", ["fa2", "fa3"])
def test_a_full_plan_drops_the_direct_planner(backend):
    """A captured wrapper planned causally on host indices, then without a
    mask on device ones (which plan() takes), then causally again attends as a
    causal full plan does: the direct planner restating its first plan would
    leave ``run`` unmasked, each query seeing the tokens after it."""
    _skip_unless_backend_runs(backend)
    batch = _prefill_batch(np.random.default_rng(2))
    wrapper, reference = _prefill_wrapper(backend), _prefill_wrapper(backend)
    on_device = {**batch, "paged_kv_indices": batch["paged_kv_indices"].cuda()}
    for causal, step in ((True, batch), (True, batch), (False, on_device), (True, batch)):
        wrapper.plan(causal=causal, dtype=torch.bfloat16, **step)
    reference.plan(causal=True, dtype=torch.bfloat16, **batch)
    cache = torch.randn(PAGES, 2, PAGE, KV, HD, dtype=torch.bfloat16, device="cuda")
    q = torch.randn(TOKENS, QO, HD, dtype=torch.bfloat16, device="cuda")
    assert torch.equal(wrapper.run(q, cache), reference.run(q, cache))


def test_an_unchecked_flashinfer_version_plans_with_flashinfer(monkeypatch):
    monkeypatch.setattr(wrappers, "DIRECT_PLAN_FLASHINFER_VERSIONS", {
        p: dataclasses.replace(c, version="0.0.0") for p, c in wrappers.DIRECT_PLAN_FLASHINFER_VERSIONS.items()
    })
    wrappers._checked_flashinfer.cache_clear()
    try:
        w = _wrapper()
        for batch in (_batch(np.random.default_rng(s)) for s in range(3)):
            w.plan(dtype=torch.bfloat16, **batch)
        assert w._direct.args is None
    finally:
        wrappers._checked_flashinfer.cache_clear()


def test_direct_plan_only_takes_host_lengths_and_indptr(monkeypatch):
    """The planner reads ``kv_lens`` and the indptr by raw pointer on the host,
    the lengths as int32; any others go through ``plan()``, which copies and
    converts them. Any FlashInfer version: the direct planner is stubbed, only
    the gate is under test."""
    wrapper = _wrapper()
    batch = _batch(np.random.default_rng(0))
    wrapper.plan(dtype=torch.bfloat16, **batch)  # sets the dtypes the gate compares
    calls = []
    monkeypatch.setattr(wrapper, "_plan_direct", lambda *a: calls.append(a[-1]))
    lens, indptr = batch["kv_lens"], batch["paged_kv_indptr"]
    for change, direct in (
        ({}, True), ({"kv_lens": lens.long()}, False), ({"kv_lens": lens.cuda()}, False),
        ({"paged_kv_indptr": indptr.cuda()}, False),
    ):
        calls.clear()
        # as if the first plan resolved to the direct path
        wrapper._direct.arm((torch.bfloat16, -1, indptr.dtype), ([], (4, 5)))
        wrapper.plan(dtype=torch.bfloat16, **{**batch, **change})
        assert bool(calls) == direct, change
