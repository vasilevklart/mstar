"""Partial KV release on a live request: the retention a committing step
declares (``KVStep.retention``) and the explicit ``KVManager.protect_prefix``
/ ``release_oldest`` pair (ported from #198's allocator-level tests onto the
pool).

The invariant everything rests on: a stream's ``page_indices`` stays a
contiguous logical stream over its committed tokens — release removes whole
pages from the front of the unprotected region and drops ``stored_len`` by
exactly the freed token count — because the planner indexes pages as
``token // page_size``. Everything here runs on CPU.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.arena import new_page_arena
from mstar.engine.resources.kv.cache import KVCache
from mstar.engine.resources.kv.config import (
    KVGroup,
    KVReqConfig,
    KVSpec,
    KVStep,
    PagedKVConfig,
    PrefixSpan,
    RetentionPolicy,
    StreamLayout,
    opening_prefix_caches,
)
from mstar.engine.resources.kv.cpu_page_pool import CPUPagePool
from mstar.engine.resources.kv.manager import KVManager, RoomMark
from mstar.engine.resources.kv.plan import SINK_PAGE
from mstar.engine.resources.kv.prefix_index import PrefixIndex
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.spec import apply_yaml_overrides, resolve_spec_dependencies
from mstar.engine.resources.step import Segment, StepContext
from mstar.engine.windowing import WindowSchedule

PS = 8  # page size used throughout


def _make_manager(max_num_pages: int = 64) -> KVManager:
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=max_num_pages * PS,
        max_num_pages=max_num_pages, page_size=PS,
    )
    return KVManager(
        cfg=cfg, name="kv", joint_comm_group=None,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
        device=torch.device("cpu"), dtype=torch.float32,
    )


def _ctx(*rids: str) -> StepContext:
    return StepContext(request_ids=tuple(rids), graph_walk="walk", slot=0, capture=False)


def _grow(
    mgr: KVManager, rid: str, label: str, span: int, commit: bool = True,
    retention: RetentionPolicy | None = None,
):
    """Admit, plan and commit one step extending ``label`` by ``span`` tokens,
    declaring ``retention`` for the stream when given (as a window commit does)."""
    step = KVStep(
        segments=(Segment(rid, label, span),), commit=commit,
        retention={} if retention is None else {(rid, label): retention},
    )
    ctx = _ctx(rid)
    outcome = mgr.admit(step, ctx)
    assert outcome.ok, outcome.reason
    mgr.plan(step, ctx)
    mgr.commit(step, ctx)
    return step, ctx


def _stream(mgr: KVManager, rid: str, label: str = "main"):
    return mgr._streams[rid][label]


def _assert_coherent(stream) -> None:
    assert len(stream.page_indices) >= -(-stream.stored_len // PS)


def _assert_pages_conserved(mgr: KVManager) -> None:
    free = mgr._arena.free_pages()
    held = [p for streams in mgr._streams.values() for s in streams.values() for p in s.page_indices]
    owned = free + held + [SINK_PAGE]
    duplicated = {p for p in owned if owned.count(p) > 1}
    assert not duplicated, f"pages owned twice: {sorted(duplicated)}"
    missing = set(range(mgr.config.max_num_pages)) - set(owned)
    assert not missing, f"pages leaked: {sorted(missing)}"


def test_basic_release_compacts_front() -> None:
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 10 * PS)
    st = _stream(m, "r")
    original = list(st.page_indices)
    gen0 = st.generation
    free0 = m._arena.num_free

    m.protect_prefix("r", 2 * PS, label="main")
    freed = m.release_oldest("r", 3 * PS, label="main")

    assert freed == 3 * PS
    assert st.page_indices == original[:2] + original[5:]
    assert st.stored_len == 7 * PS
    assert st.released == 3 * PS
    assert st.generation == gen0 + 1
    assert m._arena.num_free == free0 + 3
    _assert_coherent(st)
    _assert_pages_conserved(m)


def test_release_floors_to_whole_pages() -> None:
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 10 * PS)
    m.protect_prefix("r", PS, label="main")
    assert m.release_oldest("r", PS - 1, label="main") == 0
    assert m.release_oldest("r", 2 * PS + 3, label="main") == 2 * PS
    assert _stream(m, "r").stored_len == 8 * PS


def test_protection_boundary_page_never_freed() -> None:
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 6 * PS)
    st = _stream(m, "r")
    original = list(st.page_indices)
    # Protect 1.5 pages: the straddling page (index 1) survives.
    m.protect_prefix("r", PS + PS // 2, label="main")
    assert m.release_oldest("r", 100 * PS, label="main") == 4 * PS
    assert st.page_indices == original[:2]
    assert st.stored_len == 2 * PS


def test_partial_tail_page_never_freed() -> None:
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 4 * PS + 3)  # 5 pages, the last one partial
    st = _stream(m, "r")
    original = list(st.page_indices)
    m.protect_prefix("r", PS, label="main")
    assert m.release_oldest("r", 100 * PS, label="main") == 3 * PS
    assert st.page_indices == [original[0], original[4]]
    assert st.stored_len == PS + 3


def test_protect_validation() -> None:
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 4 * PS)
    with pytest.raises(ValueError, match="outside the committed"):
        m.protect_prefix("r", 5 * PS, label="main")
    m.protect_prefix("r", 2 * PS, label="main")
    m.protect_prefix("r", 2 * PS, label="main")  # idempotent at the same value
    with pytest.raises(ValueError, match="already"):
        m.protect_prefix("r", PS, label="main")
    m.release_oldest("r", PS, label="main")
    with pytest.raises(ValueError, match="must precede"):
        m.protect_prefix("r", 3 * PS, label="main")


def test_release_refused_under_an_admitted_step() -> None:
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 6 * PS)
    m.protect_prefix("r", PS, label="main")
    step = KVStep(segments=(Segment("r", "main", PS),))
    ctx = _ctx("r")
    assert m.admit(step, ctx).ok
    with pytest.raises(RuntimeError, match="admitted step"):
        m.release_oldest("r", PS, label="main")
    m.plan(step, ctx)
    m.commit(step, ctx)
    assert m.release_oldest("r", PS, label="main") == PS


def test_later_steps_plan_over_the_compacted_stream() -> None:
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 8 * PS)
    st = _stream(m, "r")
    m.protect_prefix("r", 2 * PS, label="main")
    m.release_oldest("r", 4 * PS, label="main")
    kept = list(st.page_indices)
    # The next step extends the compacted stream: its view spans the kept
    # pages plus the new span, indexed from token 0.
    step = KVStep(segments=(Segment("r", "main", 2 * PS),))
    ctx = _ctx("r")
    assert m.admit(step, ctx).ok
    views = m._sequence_views(list(step.segments))
    assert views[0].length == 6 * PS and views[0].to_compute == 2 * PS
    assert views[0].page_idxs[:len(kept)] == kept
    m.plan(step, ctx)
    m.commit(step, ctx)
    assert st.stored_len == 6 * PS
    _assert_pages_conserved(m)


def test_remove_request_returns_every_page() -> None:
    m = _make_manager()
    free_at_start = m._arena.num_free  # the pool keeps its sink page
    m.ingest_request("r")
    _grow(m, "r", "main", 10 * PS)
    m.protect_prefix("r", 2 * PS, label="main")
    m.release_oldest("r", 3 * PS, label="main")
    m.remove_request("r")
    assert m._arena.num_free == free_at_start
    _assert_pages_conserved(m)


class _FakePool(CPUPagePool):
    def __init__(self, max_cpu_pages: int = 64):
        self.arena = new_page_arena(max_cpu_pages)
        self.index = PrefixIndex(self.arena)
        self.offloaded, self.reserved = {}, {}
        self._unmoved = 0
        self._refused_logged_at = None
        self._refused_unlogged = 0
        self.dropped = self.written = self.cancelled = 0
        self._dropped_logged_at = None

    def copy_out(self, gpu_kv_cache, copies):
        pass

    def copy_in(self, gpu_kv_cache, copies):
        pass

    def sync(self):
        pass


def test_retention_releases_at_commit() -> None:
    """A committing step that declares a retention for its stream sheds the
    oldest unprotected pages as part of the commit that pushes it past the
    budget: the prefix stays, ``stored_len`` drops by whole pages, the
    generation moves, pages return to the arena. The policy rides on the step;
    a step that declares none releases nothing."""
    m = _make_manager(max_num_pages=64)
    m.ingest_request("r")
    prefix = 3 * PS
    _grow(m, "r", "main", prefix)
    policy = RetentionPolicy(context_budget=4 * PS, protected_prefix=prefix)
    st = _stream(m, "r")
    assert st.retention is None and st.protected_prefix == 0
    free0 = m._arena.num_free
    # Four pages of generation fit the budget exactly: nothing released.
    for _ in range(4):
        _grow(m, "r", "main", PS, retention=policy)
    assert st.protected_prefix == prefix and st.retention is policy
    assert st.released == 0 and st.stored_len == prefix + 4 * PS
    gen = st.generation
    # The fifth page is one over budget: one page (the oldest) goes.
    _grow(m, "r", "main", PS, retention=policy)
    assert st.released == PS and st.stored_len == prefix + 4 * PS
    assert st.generation > gen
    assert len(st.page_indices) == 7 and m._arena.num_free == free0 - 4
    # Committing two pages at once releases two.
    _grow(m, "r", "main", 2 * PS, retention=policy)
    assert st.released == 3 * PS and st.stored_len == prefix + 4 * PS
    _assert_coherent(st)
    _assert_pages_conserved(m)
    # A non-committing step (a denoise read) never triggers a release.
    _grow(m, "r", "main", PS, commit=False, retention=policy)
    assert st.released == 3 * PS
    # Neither does a commit that declares no retention.
    _grow(m, "r", "main", PS)
    assert st.released == 3 * PS and st.stored_len == prefix + 5 * PS


def test_retention_shortfall_carries_over() -> None:
    """Sub-page commits accumulate until a whole page is over budget; the
    realized context never exceeds the budget by a full page."""
    m = _make_manager(max_num_pages=64)
    m.ingest_request("r")
    prefix = PS
    _grow(m, "r", "main", prefix)
    budget = 3 * PS
    policy = RetentionPolicy(context_budget=budget, protected_prefix=prefix)
    st = _stream(m, "r")
    unit = 3  # tokens per unit, not page aligned
    for _ in range(40):
        _grow(m, "r", "main", unit, retention=policy)
        assert st.stored_len - prefix <= budget + PS - 1
        _assert_coherent(st)
    assert st.released > 0
    _assert_pages_conserved(m)


def test_retention_validation() -> None:
    with pytest.raises(ValueError):
        RetentionPolicy(context_budget=0)
    with pytest.raises(ValueError):
        RetentionPolicy(context_budget=-1)
    with pytest.raises(ValueError):
        RetentionPolicy(context_budget=PS, protected_prefix=-1)
    m = _make_manager()
    m.ingest_request("r")
    _grow(m, "r", "main", 2 * PS)
    # A prefix that has not committed yet is a declaration error.
    with pytest.raises(ValueError, match="protects"):
        _grow(m, "r", "main", PS, retention=RetentionPolicy(context_budget=PS, protected_prefix=4 * PS))
    # 32 committed against an 8-token prefix + 8-token budget: two pages go.
    _grow(m, "r", "main", PS, retention=RetentionPolicy(context_budget=PS, protected_prefix=PS))
    st = _stream(m, "r")
    assert st.protected_prefix == PS and st.released == 2 * PS
    # The prefix cannot move afterwards; the budget can.
    with pytest.raises(ValueError, match="already"):
        _grow(m, "r", "main", PS, retention=RetentionPolicy(context_budget=PS, protected_prefix=2 * PS))
    _grow(m, "r", "main", PS, retention=RetentionPolicy(context_budget=3 * PS, protected_prefix=PS))
    assert st.released == 2 * PS
    # Reset clears the policy with the rest of the stream state.
    m.reset_request("r", free=True)
    st = _stream(m, "r")
    assert st.retention is None and st.protected_prefix == 0 and st.released == 0


def test_retention_survives_offload_and_reload() -> None:
    """The policy rides on each committing step, so an offloaded stream comes
    back with nothing to re-install: its next window commit releases per the
    budget as before. The explicit protected prefix and the released count
    travel with the host copy."""
    m = _make_manager(max_num_pages=64)
    m._cpu_pool = _FakePool()
    m.ingest_request("r")
    prefix = 2 * PS
    _grow(m, "r", "main", prefix)
    policy = RetentionPolicy(context_budget=2 * PS, protected_prefix=prefix)
    for _ in range(4):
        _grow(m, "r", "main", PS, retention=policy)
    st = _stream(m, "r")
    assert st.released == 2 * PS and st.stored_len == prefix + 2 * PS
    assert m.offload("r") == 4
    assert m.is_offloaded("r") and not st.page_indices
    assert m.reload("r")
    st = _stream(m, "r")
    assert (st.stored_len, st.released, st.protected_prefix) == (prefix + 2 * PS, 2 * PS, prefix)
    assert st.retention is None
    _grow(m, "r", "main", PS, retention=policy)
    assert st.released == 3 * PS and st.stored_len == prefix + 2 * PS
    _assert_coherent(st)
    _assert_pages_conserved(m)


def test_protected_prefix_survives_offload_and_reload() -> None:
    m = _make_manager(max_num_pages=64)
    m._cpu_pool = _FakePool()
    m.ingest_request("r")
    _grow(m, "r", "main", 4 * PS)
    m.protect_prefix("r", 2 * PS)
    assert m.offload("r") == 4 and m.reload("r")
    assert _stream(m, "r").protected_prefix == 2 * PS
    # only the two unprotected pages go
    assert m.release_oldest("r", 4 * PS) == 2 * PS
    _assert_pages_conserved(m)


def test_window_schedule_drives_the_manager() -> None:
    """The schedule's budget, declared on every window commit and applied by
    the real pool: the retained context never exceeds the horizon plus one
    page."""
    m = _make_manager(max_num_pages=128)
    m.ingest_request("r")
    prefix = 3 * PS
    _grow(m, "r", "main", prefix)
    schedule = WindowSchedule(total_units=48, window_units=8, context_units=16)
    tpu = PS // 2
    policy = schedule.retention(tpu, prefix)
    assert policy.context_budget == 16 * tpu and policy.protected_prefix == prefix
    for w in schedule.windows():
        _grow(m, "r", "main", (w.commit_end - w.commit_start) * tpu, retention=policy)
        st = _stream(m, "r")
        retained_units = (st.stored_len - prefix) // tpu
        # Never more than the context horizon plus one page's worth of slack.
        assert retained_units <= schedule.context_units + PS // tpu
        _assert_pages_conserved(m)
    st = _stream(m, "r")
    assert st.released == (schedule.total_units - 16) * tpu


# --- sliding layers: the group with the window keeps the last tokens --------

# Layer 0 is full and layers 1 and 2 slide, so a sliding page holds PS/2 tokens
# of two layers: the same bytes as a full page.
WINDOW = 10
SLIDING = (1, 2)


def _specs(cfg: PagedKVConfig, sliding=SLIDING, window: int = WINDOW, prompt_sink: bool = False) -> dict:
    """``cfg``, an attention over it that keeps ``window`` of the ``sliding`` layers (and with
    ``prompt_sink`` each request's prompt), and one that runs the rest."""
    return {
        "kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg),
        "local": AttentionSpec(resource_key="local", nodes={"LLM"}, config=AttentionConfig(
            "kv", sliding_window=window, layers=sliding, prompt_sink=prompt_sink,
        )),
        "full": AttentionSpec(resource_key="full", nodes={"LLM"}, config=AttentionConfig("kv")),
    }


def _windowed(cfg: PagedKVConfig, sliding=SLIDING, window: int = WINDOW, prompt_sink: bool = False) -> PagedKVConfig:
    resolve_spec_dependencies(list(_specs(cfg, sliding, window, prompt_sink).values()))
    return cfg


def _window_manager(
    max_num_pages: int = 32, joint_comm_group=None, config: dict | None = None, prompt_sink: bool = False, **kw,
) -> KVManager:
    cfg = _windowed(PagedKVConfig(
        num_layers=3, num_kv_heads=1, head_dim=4, max_seq_len=4096,
        max_num_pages=max_num_pages, page_size=PS, **(config or {}),
    ), prompt_sink=prompt_sink)
    return KVManager(
        cfg=cfg, name="kv", joint_comm_group=joint_comm_group,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
        device=torch.device("cpu"), dtype=torch.float32, **kw,
    )


def _grow_writing(m: KVManager, rid: str, start: int, span: int) -> None:
    """One step of ``span`` tokens whose K, in every layer, is the token's position."""
    step = KVStep(segments=(Segment(rid, "main", span),))
    ctx = _ctx(rid)
    assert m.admit(step, ctx).ok
    m.plan(step, ctx)
    k = torch.arange(start, start + span, dtype=torch.float32)[:, None, None].expand(span, 1, 4)
    for layer in range(3):
        m.write_kv(k, -k, layer_idx=layer, label="main")
    m.commit(step, ctx)


def _held_positions(m: KVManager, stream, layer: int, page_size: int) -> list[int]:
    view = m.layer_view(layer)
    return [
        int(view[stream.page_indices[i // page_size], 0, i % page_size, 0, 0])
        for i in range(stream.stored_len)
    ]


def test_sliding_layers_keep_a_window() -> None:
    """A long request's sliding layers hold about the window, its newest tokens, while its
    full layer holds every token; what the window drops goes back to the pool."""
    m = _window_manager()
    kept = m.config.groups[1]
    budget, page_size = kept.retention.context_budget, kept.page_size
    free = m._arena.num_free
    m.ingest_request("r")
    total = 50
    _grow_writing(m, "r", 0, total)
    for _ in range(30):
        _grow_writing(m, "r", total, 1)
        total += 1
        st = _stream(m, "r")
        window = st.groups[1]
        assert budget <= window.stored_len < budget + page_size
        assert window.released + window.stored_len == total
        assert len(window.page_indices) == -(-window.stored_len // page_size)
        m.assert_pages_conserved()
    # in pages of every layer, as max_num_pages counts them
    assert m.page_counts().total == m.config.max_num_pages - 1
    assert st.stored_len == total and st.released == 0
    assert _held_positions(m, st, 0, PS) == list(range(total))
    for layer in SLIDING:
        assert _held_positions(m, window, layer, page_size) == list(range(window.released, total))
    m.remove_request("r")
    assert m._arena.num_free == free


def test_a_window_pool_holds_the_bytes_of_max_num_pages() -> None:
    """max_num_pages counts 128-token pages of every layer where the page size is derived, so
    a pool that keeps a window, at the page its window derives, holds the bytes it would
    keeping every token."""
    geometry = dict(num_layers=4, num_kv_heads=1, head_dim=4, max_seq_len=4096, max_num_pages=3)
    whole, windowed = PagedKVConfig(**geometry), _windowed(PagedKVConfig(**geometry), (1, 2, 3))
    assert (whole.tokens_per_page, windowed.tokens_per_page) == (128, 192)
    # a copy declares what the original did, so it derives the same page and bytes again
    copied = _windowed(dataclasses.replace(windowed), (1, 2, 3))
    cpu = torch.device("cpu")
    for pool in (windowed, copied):
        assert KVCache(pool, cpu, torch.float32).tensor.nbytes == KVCache(whole, cpu, torch.float32).tensor.nbytes


class _CopyingPool(_FakePool):
    """Moves each page's bytes, so a round trip can be checked."""

    def __init__(self):
        super().__init__()
        self.host: dict[int, torch.Tensor] = {}

    def copy_out(self, gpu_kv_cache, copies):
        for gpu, cpu in zip(copies.gpu, copies.cpu, strict=True):
            self.host[cpu] = gpu_kv_cache[:, gpu].clone()

    def copy_in(self, gpu_kv_cache, copies):
        for gpu, cpu in zip(copies.gpu, copies.cpu, strict=True):
            gpu_kv_cache[:, gpu] = self.host[cpu]


def test_window_survives_offload_and_reload() -> None:
    """Both groups' pages go to the host and come back, bytes and window intact."""
    m = _window_manager()
    m._cpu_pool = _CopyingPool()
    m.ingest_request("r")
    _grow_writing(m, "r", 0, 50)
    st = _stream(m, "r")
    window = st.groups[1]
    held = len(st.pages())
    kept = (window.stored_len, window.released)
    expected = [_held_positions(m, st, 0, PS)] + [_held_positions(m, window, i, PS // 2) for i in SLIDING]
    assert m.offload("r") == held
    assert not window.page_indices and m._cpu_pool.arena.num_free == 64 - held
    m.kv_cache.tensor.fill_(-1)
    assert m.reload("r")
    assert (window.stored_len, window.released) == kept
    assert [_held_positions(m, st, 0, PS)] + [_held_positions(m, window, i, PS // 2) for i in SLIDING] == expected
    assert m._cpu_pool.arena.num_free == 64
    m.assert_pages_conserved()


def test_a_pool_derives_its_groups_wherever_it_is_resolved() -> None:
    """The pool's groups come from its attentions each time the specs are resolved, after a
    deployment's overrides, so its page_size is checked against them, and resolving again
    changes nothing."""
    geometry = dict(num_layers=3, num_kv_heads=1, head_dim=4, max_seq_len=64)
    unresolved = PagedKVConfig(**geometry, page_size=PS)
    unresolved.apply_yaml_overrides(page_size=7)
    with pytest.raises(ValueError):
        _windowed(unresolved)
    specs = _specs(PagedKVConfig(**geometry))
    apply_yaml_overrides(list(specs.values()), {"resources": {"kv": {"page_size": 2 * PS}}})
    resolve_spec_dependencies(list(specs.values()))
    assert [g.page_size for g in specs["kv"].config.groups] == [2 * PS, PS]
    # a deployment's page size rescues a declared one the layers can't split, as validation
    # accepts it: the overrides apply before the derivation checks them
    four = {**geometry, "num_layers": 4, "page_size": 128}
    with pytest.raises(ValueError):
        _windowed(PagedKVConfig(**four), (1, 2, 3))
    specs = _specs(PagedKVConfig(**four), (1, 2, 3))
    apply_yaml_overrides(list(specs.values()), {"resources": {"kv": {"page_size": 192}}})
    assert [g.page_size for g in specs["kv"].config.groups] == [192, 64]


@pytest.mark.parametrize(("layers", "sliding", "pages"), [
    (52, tuple(i for i in range(52) if i % 4 != 3), (192, 64)),   # 13 full, 39 sliding
    (62, tuple(i for i in range(62) if i % 4 != 1), (184, 64)),   # 16 full, 46 sliding
    (11, tuple(range(3, 11)), (176, 66)),                         # 3 full, 8 sliding
    (11, tuple(range(8, 11)), (66, 176)),                         # 8 full, 3 sliding
    (32, (31,), (64, 1984)),                                      # 31 full, 1 sliding: pages past a short window
])
def test_an_unset_page_size_is_whole_for_both_groups(layers, sliding, pages) -> None:
    cfg = _windowed(PagedKVConfig(num_layers=layers, num_kv_heads=1, head_dim=4, max_seq_len=64), sliding, 4)
    assert tuple(group.page_size for group in cfg.groups) == pages


def test_window_pool_refusals_and_tp_offload(monkeypatch) -> None:
    with pytest.raises(ValueError, match="reads this pool"):
        _window_manager(needs_remote_transfer=True)
    # a model that keys labels still starts, without a prefix cache (a limitation for now)
    m = _window_manager()
    assert not m.config.prefix_cache
    # so the startup rule leaves it shut, for the engines and the router's mirrors alike
    assert not opening_prefix_caches([KVSpec(resource_key="kv", nodes={"LLM"}, config=m.config)], {"LLM": 1}, True)
    m.ingest_request("r")
    free = m._arena.num_free
    step = KVStep(segments=(Segment("r", "main", 4),), pre_forks=(("main", "other"),))
    outcome = m.admit(step, _ctx("r"))
    assert not outcome.ok and outcome.reason.terminal
    assert m._arena.num_free == free
    with pytest.raises(ValueError):
        m.write_slots()
    # no prefix cache, so prefix_cache_tp has no hit order for an offload to break
    monkeypatch.setattr(manager_mod, "CPUPagePool", lambda **kw: _FakePool())
    _window_manager(
        joint_comm_group=SimpleNamespace(rank=0, world_size=2),
        config=dict(num_qo_heads=2, prefix_cache_tp=True, cpu_offload_pages=4),
    )


# --- every layer slides: the pool's one group keeps the window --------------


def _window_only_manager(max_num_pages: int = 32, **kw) -> KVManager:
    """Three layers, every one read through a window of WINDOW: one group, in pages of PS. With
    ``prompt_sink`` the attention reads each request's prompt too, so the group keeps it."""
    prompt_sink = kw.pop("prompt_sink", False)
    cfg = PagedKVConfig(num_layers=3, num_kv_heads=1, head_dim=4, max_seq_len=4096,
                        max_num_pages=max_num_pages, page_size=PS)
    resolve_spec_dependencies([
        KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg),
        AttentionSpec(resource_key="local", nodes={"LLM"}, config=AttentionConfig(
            "kv", sliding_window=WINDOW, layers=(0, 1, 2), prompt_sink=prompt_sink,
        )),
    ])
    return KVManager(
        cfg=cfg, name="kv", joint_comm_group=None,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
        device=torch.device("cpu"), dtype=torch.float32, **kw,
    )


def test_a_pool_whose_every_layer_slides_keeps_only_the_window() -> None:
    """Every layer of the pool reads through the window (Gemma 4's sliding pool, beside its
    global layers' own pool): its one group keeps about the window, the newest tokens, and
    what falls out goes back to the pool at each commit."""
    m = _window_only_manager()
    assert m.config.groups == (KVGroup((0, 1, 2), PS, RetentionPolicy(context_budget=2 * PS)),)
    assert m.config.keeps_window and not m.config.prefix_cache
    free = m._arena.num_free
    m.ingest_request("r")
    total = 50
    _grow_writing(m, "r", 0, total)
    for _ in range(30):
        _grow_writing(m, "r", total, 1)
        total += 1
        st = _stream(m, "r")
        assert 2 * PS <= st.stored_len < 3 * PS
        assert st.released + st.stored_len == total
        assert len(st.page_indices) == -(-st.stored_len // PS)
        m.assert_pages_conserved()
    for layer in range(3):
        assert _held_positions(m, st, layer, PS) == list(range(st.released, total))
    m.remove_request("r")
    assert m._arena.num_free == free


def test_a_window_releases_alike_on_the_arena_path_and_the_row_path(monkeypatch) -> None:
    """A step with nothing to index or check commits its rows in one arena call
    (`PageArena.commit_rows`), and a window over every layer then releases on those rows, and
    settles each one's allotment once its prompt is written, as the per-row path does; a padding
    row holds nothing and releases nothing."""
    prompts = (50, 7, 30)

    def run(debug: bool) -> list:
        monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", debug)
        m = _window_only_manager(max_num_pages=64)
        m.local_loops = frozenset({"loop"})
        rids = ("a", "b", "c")
        for rid, prompt in zip(rids, prompts, strict=True):
            layout = StreamLayout(spans=(PrefixSpan(prompt, prompt, "walk"),), growth=(("loop", 1),))
            m.ingest_request(rid, KVReqConfig(kv_layout={"main": layout}, loop_caps={"loop": 40}))
            m.ask(rid, "LLM", "walk")
            assert m.reserve(rid, "LLM", "walk", None) is None
        seen = []
        for i in range(40):
            # the prompts in chunks of up to 20, then one token a step
            spans = [min(20, max(1, n - 20 * i)) for n in prompts]
            step = KVStep(segments=(*(Segment(r, "main", n) for r, n in zip(rids, spans, strict=True)),
                                    Segment("pad", "main", 3)))
            ctx = _ctx(*rids)
            ctx.set_padded_rids((*rids, "pad"))
            assert m.admit(step, ctx).ok
            m.plan(step, ctx)
            m.commit(step, ctx)
            seen.append([(st.stored_len, st.released, st.page_indices.tolist(), m._allotments[r].pages)
                         for r, st in ((r, _stream(m, r)) for r in rids)])
        m.assert_pages_conserved()
        return seen

    seen = run(debug=False)
    assert seen == run(debug=True)
    # the 50-token prompt's allotment settled to its window once written
    assert seen[-1][0][3] < seen[0][0][3]


def test_a_window_over_every_layer_survives_offload_and_reload() -> None:
    m = _window_only_manager()
    m._cpu_pool = _CopyingPool()
    m.ingest_request("r")
    _grow_writing(m, "r", 0, 50)
    st = _stream(m, "r")
    kept, held = (st.stored_len, st.released), len(st.pages())
    expected = [_held_positions(m, st, layer, PS) for layer in range(3)]
    assert m.offload("r") == held
    m.kv_cache.tensor.fill_(-1)
    assert m.reload("r")
    assert (st.stored_len, st.released) == kept
    assert [_held_positions(m, st, layer, PS) for layer in range(3)] == expected
    # and the window goes on releasing from where it was
    for total in range(50, 60):
        _grow_writing(m, "r", total, 1)
    assert st.released + st.stored_len == 60 and st.stored_len < 3 * PS
    assert _held_positions(m, st, 2, PS) == list(range(st.released, 60))
    m.assert_pages_conserved()


def test_a_window_over_every_layer_refuses_what_it_cant_keep() -> None:
    with pytest.raises(ValueError, match="reads this pool"):
        _window_only_manager(needs_remote_transfer=True)
    m = _window_only_manager()
    # a rebuild writes the whole history as a prompt, which the window's count of a drop leaves
    # out, so a node with a rebuild policy is refused at load (`Engine._check_rebuild_policies`)
    assert not m.supports_drop and _window_manager().supports_drop
    m.ingest_request("r")
    _grow(m, "r", "main", 4)
    free = m._arena.num_free
    for step in (
        KVStep(segments=(Segment("r", "main", 4),), pre_forks=(("main", "other"),)),
        # a step's own retention would release the same pages by another budget
        KVStep(segments=(Segment("r", "main", 4),), retention={("r", "main"): RetentionPolicy(PS)}),
    ):
        outcome = m.admit(step, _ctx("r"))
        assert not outcome.ok and outcome.reason.terminal
        assert m._arena.num_free == free
    # a rewind past a commit's release would leave the window short
    with pytest.raises(NotImplementedError):
        m.correct_len("r", "main", -1)
    assert m.resident_refusal() is not None
    # a placement by position would stripe the window's one group
    with pytest.raises(ValueError, match="context_parallel"):
        m.config.placed_groups("kv", 2)


@pytest.mark.parametrize("every_layer", [True, False])
@pytest.mark.parametrize("prompt_sink", [False, True])
def test_a_guaranteed_window_keeps_room_for_its_cycle(every_layer, prompt_sink) -> None:
    """Past its prompt a window's allotment drops to what it holds, but not below what its growth
    cycles through: a page more than it holds right after a release, until the next commit frees
    one. Dropped to what it held, a guaranteed request then took that page from the room, which
    another request could have taken, at the first decode step that crossed a page. The same with
    the prompt kept beside the window."""
    manager = _window_only_manager if every_layer else _window_manager
    m = manager(max_num_pages=40, prompt_sink=prompt_sink)
    m.local_loops = frozenset({"loop"})
    # no moves, so `a` lends nothing of what it hasn't written
    m.moves = False
    prompt = StreamLayout(spans=(PrefixSpan(64, 64, "walk"),), growth=(("loop", 1),))
    # no host pool and no rebuild: `a` reserves what it grows into
    m.ingest_request("a", KVReqConfig(kv_layout={"main": prompt}, loop_caps={"loop": 40}, rebuildable=False))
    assert m.ask("a", "LLM", "walk") is not None and "a" in m._guaranteed
    assert m.reserve("a", "LLM", "walk", None) is None
    allotment = m._allotments["a"]
    for i, span in enumerate((64, *[1] * 40)):
        _grow(m, "a", "main", span)
        assert len(_stream(m, "a").pages()) <= allotment.pages, "a guaranteed request held more than its allotment"
        m.assert_pages_conserved()
        if every_layer and not i:
            # so a request asking for every free page waits, rather than take the page `a` cycles through
            pages = m._arena.num_free
            other = StreamLayout(spans=(PrefixSpan(pages * PS, pages * PS, "walk"),), growth=(("loop", 1),))
            m.ingest_request("b", KVReqConfig(kv_layout={"main": other}, loop_caps={"loop": 1}))
            m.ask("b", "LLM", "walk")
            assert isinstance(m.reserve("b", "LLM", "walk", None), RoomMark)
    assert _stream(m, "a").group(m._layer_group[2]).released > 0


# --- a window that keeps the prompt (R-SWA): the pages between go back ------


@pytest.mark.parametrize("prompt", [1, 21, 24, 40])
def test_a_window_that_keeps_the_prompt_frees_the_pages_between(prompt) -> None:
    """Each request keeps its prompt, in whole pages, and the window's newest tokens; the pages
    between go back to the pool. Past the prompt's pages the stream always holds the window, so
    once anything is released the window lies wholly past them, and the prompt stays at the
    front: what an attention reading both (Unlimited-OCR's prompt pass) reads, unmoved."""
    m = _window_only_manager(max_num_pages=48, prompt_sink=True)
    (group,) = m.config.groups
    assert group == KVGroup((0, 1, 2), PS, RetentionPolicy(context_budget=2 * PS), keeps_prompt=True)
    kept, budget = -(-prompt // PS) * PS, 2 * PS
    layout = StreamLayout(spans=(PrefixSpan(prompt, prompt, "walk"),), growth=(("loop", 1),))
    m.ingest_request("r", KVReqConfig(kv_layout={"main": layout}, loop_caps={"loop": 80}))
    _grow_writing(m, "r", 0, prompt)
    st, peak = _stream(m, "r"), len(_stream(m, "r").page_indices)
    for total in range(prompt + 1, prompt + 81):
        _grow_writing(m, "r", total - 1, 1)
        peak = max(peak, len(st.page_indices))
        assert st.released + st.stored_len == total
        held = _held_positions(m, st, 2, PS)
        assert held[:kept] == list(range(min(total, kept)))
        if st.released:
            assert held[kept:] == list(range(kept + st.released, total))
            assert len(held) - kept >= WINDOW
        assert st.stored_len < kept + budget + PS
        m.assert_pages_conserved()
    assert st.released > 0
    # its footprint counts the prompt and the window, not the reply
    footprint = layout.pages({"loop": 80}, PS, group.retention_for(layout))
    assert peak <= footprint == st.footprint < layout.pages({"loop": 80}, PS)


@pytest.mark.parametrize("prompt", [1, 21, 32, 45])
def test_a_window_beside_full_layers_keeps_the_prompt(prompt) -> None:
    """The same in a window group beside full layers, its pages PS/2 tokens, the prompt written in
    chunks: the full layer keeps every token, the window the prompt and its newest tokens."""
    m = _window_manager(max_num_pages=64, prompt_sink=True)
    group, page = m.config.groups[1], PS // 2
    assert group.keeps_prompt and group.retention.context_budget == 12
    kept = -(-prompt // page) * page
    layout = StreamLayout(spans=(PrefixSpan(prompt, prompt, "walk"),), growth=(("loop", 1),))
    m.ingest_request("r", KVReqConfig(kv_layout={"main": layout}, loop_caps={"loop": 150}))
    st, total = _stream(m, "r"), 0
    while total < prompt:
        span = min(7, prompt - total)
        _grow_writing(m, "r", total, span)
        total += span
        assert st.groups[1].released == 0
    for total in range(prompt, prompt + 150):
        _grow_writing(m, "r", total, 1)
    window = st.groups[1]
    held = _held_positions(m, window, 2, page)
    assert window.released > 0 and held[:kept] == list(range(kept))
    assert held[kept:] == list(range(kept + window.released, prompt + 150)) and len(held) - kept >= WINDOW
    assert _held_positions(m, st, 0, PS) == list(range(prompt + 150))
    m.assert_pages_conserved()


def test_a_window_that_keeps_the_prompt_keeps_every_token_without_a_layout() -> None:
    """A stream with no layout has no prompt the pool can tell, so it releases nothing rather
    than the prompt."""
    m = _window_only_manager(prompt_sink=True)
    m.ingest_request("r")
    _grow_writing(m, "r", 0, 50)
    for total in range(50, 60):
        _grow_writing(m, "r", total, 1)
    assert _stream(m, "r").released == 0 and _stream(m, "r").stored_len == 60


def test_a_window_that_keeps_the_prompt_survives_offload_and_reload(monkeypatch) -> None:
    """On both commit paths, and across a move to the host and back."""
    for debug in (False, True):
        monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", debug)
        m = _window_only_manager(prompt_sink=True)
        m._cpu_pool = _CopyingPool()
        layout = StreamLayout(spans=(PrefixSpan(21, 21, "walk"),), growth=(("loop", 1),))
        m.ingest_request("r", KVReqConfig(kv_layout={"main": layout}, loop_caps={"loop": 60}))
        _grow_writing(m, "r", 0, 21)
        for total in range(21, 50):
            _grow_writing(m, "r", total, 1)
        st = _stream(m, "r")
        before = (st.stored_len, st.released, _held_positions(m, st, 1, PS))
        assert st.released > 0
        assert m.offload("r") > 0
        m.kv_cache.tensor.fill_(-1)
        assert m.reload("r")
        assert (st.stored_len, st.released, _held_positions(m, st, 1, PS)) == before
        for total in range(50, 70):
            _grow_writing(m, "r", total, 1)
        assert _held_positions(m, st, 1, PS) == list(range(24)) + list(range(24 + st.released, 70))
        m.assert_pages_conserved()
