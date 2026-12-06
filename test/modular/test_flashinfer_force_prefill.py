"""A packed capture whose rows are all one token long (bs == num_tokens) still
plans prefill attention: its forward reads per-row token offsets (qo_indptr),
which the decode wrapper does not have. An eager step of such rows plans the
decode wrapper, and each row is then its own last token. An eager step with as
many tokens as rows, some of them in one row, plans prefill."""
import types

import pytest
import torch

from mstar.engine.resources import BucketKey, SlotLease
from mstar.engine.resources.attn import flashinfer
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.plan import KVPlanOutput, SequenceView, build_paged_indptrs


class _Decode:
    def __init__(self, **kwargs):
        pass

    def plan(self, **kwargs):
        pass


class _Prefill:
    def __init__(self, **kwargs):
        pass

    def plan(self, **kwargs):
        # what `select_last_hidden` reads off FlashInfer's wrapper
        self._qo_indptr_buf = kwargs.get("qo_indptr")


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(flashinfer, "FlashInferDecodeWrapper", _Decode)
    monkeypatch.setattr(flashinfer, "FlashInferPrefillWrapper", _Prefill)
    kv_config = PagedKVConfig(
        num_layers=1, head_dim=8, num_qo_heads=1, num_kv_heads=1, page_size=16, max_num_pages=4,
        max_seq_len=64,
    )
    manager = flashinfer.FlashInferManager("kv", torch.device("cpu"), torch.float32, kv_config)
    manager._workspaces = types.SimpleNamespace(get=lambda label, slot: None)
    return manager


def _lease(walk: str, bs: int, num_tokens: int) -> SlotLease:
    return SlotLease(slot=0, bucket=BucketKey(
        graph_walk=walk, cg_key_info=None, bs=bs, num_tokens=num_tokens,
    ))


def test_a_one_token_per_row_bucket_plans_decode(manager):
    wrapper = manager._cg_wrapper(_lease("decode", 4, 4), "main", 4, force_prefill=False)
    assert isinstance(wrapper, _Decode)


def test_a_packed_bucket_of_one_token_rows_plans_prefill(manager):
    wrapper = manager._cg_wrapper(_lease("prefill", 4, 4), "main", 4, force_prefill=True)
    assert isinstance(wrapper, _Prefill)


def _plan_eager(manager, views, force_prefill=False):
    """Plan an eager step of ``views``, as the KV pool hands them over."""
    out = KVPlanOutput(build_paged_indptrs(views, page_size=16), views)
    ctx = types.SimpleNamespace(
        resident=None, slot_lease=None, is_preplan=False, force_prefill=force_prefill, slot=0, plan_phase="res.plan",
        plan_results={"kv": {"main": out}},
    )
    manager.plan(AttentionStep(causal=True), ctx)


def test_an_eager_step_of_a_packed_region_plans_prefill_on_one_token_rows(manager):
    # a packed region's step with no bucket runs eagerly, and its forward reads qo_indptr
    _plan_eager(manager, [SequenceView(rid, "main", [1 + i], 1, 1) for i, rid in enumerate("abc")], force_prefill=True)
    assert isinstance(manager._current_plan_states["main"], _Prefill)


def test_an_eager_step_of_one_token_prompts_samples_every_row(manager):
    _plan_eager(manager, [SequenceView(rid, "main", [1 + i], 1, 1) for i, rid in enumerate("abc")])
    assert isinstance(manager._current_plan_states["main"], _Decode)
    hidden = torch.randn(3, 8)
    assert torch.equal(manager.select_last_hidden(hidden), hidden)
    # a label this step never planned is a caller bug, not one-token rows
    with pytest.raises(RuntimeError, match="no plan for label 'other'"):
        manager.select_last_hidden(hidden, label="other")


@pytest.mark.parametrize(("spans", "kind"), [
    ((1, 1, 1), _Decode),
    # as many tokens as rows: the decode kernel would read row a's second query against row b's keys
    ((2, 0), _Prefill),
    ((0, 2), _Prefill),
    ((2, 0, 1), _Prefill),
    ((2, 1), _Prefill),
])
def test_an_eager_step_plans_decode_only_when_every_row_queries_one_token(manager, spans, kind):
    _plan_eager(manager, [SequenceView(f"r{i}", "main", [1 + i], 2, span) for i, span in enumerate(spans)])
    assert isinstance(manager._current_plan_states["main"], kind)


@pytest.mark.parametrize(("spans", "last"), [
    ((2, 0), [1, 1]),
    ((0, 2), [0, 1]),
    ((2, 0, 1), [1, 1, 2]),
], ids=["empty-last", "empty-first", "empty-middle"])
def test_a_padding_row_that_queries_nothing_reads_a_token_inside_the_step(manager, spans, last):
    # an index of -1 is out of range for index_select. Only a row that pads the step gets here: `at_last_token`
    # refuses a real one, which has no token to sample from
    _plan_eager(manager, [SequenceView(f"r{i}", "main", [1 + i], 2, span) for i, span in enumerate(spans)])
    hidden = torch.arange(sum(spans), dtype=torch.float32).unsqueeze(1)
    assert manager.select_last_hidden(hidden).squeeze(1).tolist() == last
