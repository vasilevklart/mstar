"""Under GQA on Hopper, `flashinfer_backend: auto` plans a step of short rows (a verify block, a short chunk) on
FlashInfer's fa2 kernel, which runs them several times faster than its SM90 kernel (`SHORT_ROW_QUERIES`)."""
import types

import pytest
import torch

from mstar.engine.resources import BucketKey, SlotLease
from mstar.engine.resources.attn import block_causal, flashinfer
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.context_parallel import SPPlacement
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.plan import KVPlanOutput, SequenceView, build_paged_indptrs

SHORT = flashinfer.SHORT_ROW_QUERIES


class _Wrapper:
    def __init__(self, **kwargs):
        self.backend = kwargs["backend"]

    def plan(self, **kwargs):
        pass


class _Decode(_Wrapper):
    pass


class _Prefill(_Wrapper):
    pass


def _manager(monkeypatch, capability=(9, 0), qo_heads=8, kv_heads=2, backend="auto", layers=1, window=None,
             cls=flashinfer.FlashInferManager, **kwargs):
    monkeypatch.setattr(flashinfer, "FlashInferDecodeWrapper", _Decode)
    monkeypatch.setattr(flashinfer, "FlashInferPrefillWrapper", _Prefill)
    monkeypatch.setattr(block_causal, "PagedBlockCausalWrapper", _Prefill)
    monkeypatch.setattr(flashinfer.current_platform, "cuda_capability", lambda device=None: capability)
    kv_config = PagedKVConfig(
        num_layers=layers, head_dim=8, num_qo_heads=qo_heads, num_kv_heads=kv_heads, page_size=16, max_num_pages=64,
        max_seq_len=1024,
    )
    if window is not None:
        kv_config.keep_window(window, (layers - 1,))
        kwargs.update(sliding_window=window, layers=(layers - 1,))
    manager = cls(kv_cache="kv", device=torch.device("cpu"), dtype=torch.bfloat16, kv_config=kv_config,
                  backend=backend, **kwargs)
    manager._workspaces = types.SimpleNamespace(get=lambda label, slot: None)
    return manager


def _eager(manager, *spans, causal=True) -> _Wrapper:
    views = [SequenceView(f"r{i}", "main", [1 + 4 * i, 2 + 4 * i, 3 + 4 * i], 40 + span, span)
             for i, span in enumerate(spans)]
    ctx = types.SimpleNamespace(
        resident=None, slot_lease=None, is_preplan=False, force_prefill=False, slot=0, plan_phase="res.plan",
        plan_results={"kv": {"main": KVPlanOutput(build_paged_indptrs(views, page_size=16), views)}},
    )
    manager.plan(AttentionStep(causal=causal), ctx)
    return manager._current_plan_states["main"]


@pytest.mark.parametrize("spans", [(4, 4), (2, 1, 3), (SHORT,), (1, SHORT, 7)], ids=str)
def test_an_eager_step_of_short_rows_plans_on_fa2(monkeypatch, spans):
    wrapper = _eager(_manager(monkeypatch), *spans)
    assert (type(wrapper), wrapper.backend) == (_Prefill, "fa2")


@pytest.mark.parametrize("spans", [(SHORT + 1,), (4, SHORT + 1, 4)], ids=str)
def test_an_eager_step_with_a_longer_row_keeps_auto(monkeypatch, spans):
    wrapper = _eager(_manager(monkeypatch), *spans)
    assert (type(wrapper), wrapper.backend) == (_Prefill, "auto")


@pytest.mark.parametrize(("capability", "qo_heads", "kv_heads", "backend"), [
    ((8, 0), 8, 2, "auto"), ((10, 0), 8, 2, "auto"), (None, 8, 2, "auto"), ((9, 0), 4, 4, "auto"),
    ((9, 0), 8, 2, "fa3"),
], ids=["sm80", "sm100", "no-cuda", "mha", "fa3-named"])
def test_short_rows_keep_the_backend_elsewhere(monkeypatch, capability, qo_heads, kv_heads, backend):
    manager = _manager(monkeypatch, capability, qo_heads, kv_heads, backend)
    assert _eager(manager, 4, 4).backend == backend


def test_a_block_causal_step_keeps_its_one_wrapper(monkeypatch):
    manager = _manager(monkeypatch, cls=block_causal.FlashInferBlockCausalManager, block_size=4)
    assert _eager(manager, 4, 4, causal=False).backend == "auto"


def test_no_step_over_an_sp_placed_pool_takes_fa2_unasked(monkeypatch):
    # a window's layers are whole on every partner, so not placed, but prefill in the pool's lockstep steps (#1363)
    manager = _manager(monkeypatch, layers=2, window=64)
    manager.bind_dependencies({"kv": types.SimpleNamespace(placement=SPPlacement(size=2, index=0, group=None))})
    assert manager._eager_wrapper("main", False, 0, torch.tensor([0, 4, 8])).backend == "auto"


def test_short_and_long_steps_keep_a_wrapper_each(monkeypatch):
    manager = _manager(monkeypatch)
    short, long = _eager(manager, 4, 4), _eager(manager, 64)
    assert (short.backend, long.backend) == ("fa2", "auto")
    assert _eager(manager, 2, 3) is short and _eager(manager, 40) is long
    # one-token rows still decode
    assert type(_eager(manager, 1, 1)) is _Decode


def _bucket(manager, rows: int, tokens: int) -> _Wrapper:
    lease = SlotLease(slot=0, bucket=BucketKey(graph_walk="verify", cg_key_info=None, bs=rows, num_tokens=tokens))
    return manager._cg_wrapper(lease, "main", rows, force_prefill=False)


@pytest.mark.parametrize(("rows", "tokens", "backend"), [
    (8, 32, "fa2"), (4, 4 * SHORT, "fa2"), (1, SHORT + 1, "auto"), (2, 256, "auto"),
], ids=["span-4", "at-the-cap", "past-it", "chunk"])
def test_a_captured_bucket_plans_by_its_tokens_a_row(monkeypatch, rows, tokens, backend):
    assert _bucket(_manager(monkeypatch), rows, tokens).backend == backend


def test_a_captured_bucket_keeps_auto_under_mha(monkeypatch):
    assert _bucket(_manager(monkeypatch, qo_heads=4, kv_heads=4), 8, 32).backend == "auto"
