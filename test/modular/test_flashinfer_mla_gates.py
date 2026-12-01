"""When the FlashInfer MLA kernel serves a plan, and what happens when it cannot."""
import sys
import types

import pytest
import torch

from mstar.engine.resources.attn import flashinfer_mla as fm
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttnBackend
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.step import SlotLease


@pytest.fixture
def fake_flashinfer(monkeypatch):
    fake = types.ModuleType("flashinfer")
    monkeypatch.setitem(sys.modules, "flashinfer", fake)
    fm._flashinfer_at_least.cache_clear()
    yield fake
    fm._flashinfer_at_least.cache_clear()


@pytest.mark.parametrize("version, kpe0", [
    ("0.6.14", False), ("0.6.17", False), ("0.6.18", True), ("0.6.18.post1", True), ("0.7.0", True),
])
def test_kpe0_needs_flashinfer_0_6_18(fake_flashinfer, version, kpe0):
    fake_flashinfer.__version__ = version
    assert fm.flashinfer_mla_supports(512, 0) is kpe0
    assert fm.flashinfer_mla_supports(512, 64)
    assert not fm.flashinfer_mla_supports(256, 0)


def test_fallback_refuses_a_capture_lease():
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                  max_num_pages=8, num_qo_heads=2, layout=KVLayout.MLA,
                  kv_lora_rank=32, qk_rope_head_dim=0)
    attn = fm.FlashInferMLAManager("kv", torch.device("cpu"), torch.float32, kv, sm_scale=0.1)
    assert not attn.uses_kernel
    with pytest.raises(RuntimeError, match="CUDA graph"):
        attn._cg_wrapper(SlotLease(slot=0, bucket=None), "main", num_rows=1)


def test_build_takes_the_mla_backend_on_a_paged_cache():
    """``AttentionManager.build`` checks each backend against its KV config type
    before dispatching; the MLA backend has to be in that table."""
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                       max_num_pages=8, num_qo_heads=2, layout=KVLayout.MLA,
                       kv_lora_rank=32, qk_rope_head_dim=0)
    info = EngineResourceInfo(
        device=torch.device("cpu"), kv_dtype=torch.float32,
        dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=kv)},
    )
    spec = AttentionSpec(
        resource_key="attn", nodes={"LLM"},
        config=AttentionConfig(kv_cache="kv", backend=AttnBackend.FLASHINFER_MLA, sm_scale=0.1),
    )
    assert isinstance(AttentionManager.build(spec, info), fm.FlashInferMLAManager)


def test_eager_wrappers_are_per_slot():
    """A plan stages into a pinned buffer the wrapper holds and copies it to the
    device without blocking: one wrapper per slot keeps plan(N+1) off step N's
    queued copy, as FlashInferManager does since #243."""
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                       max_num_pages=8, num_qo_heads=2, layout=KVLayout.MLA,
                       kv_lora_rank=32, qk_rope_head_dim=0)
    attn = fm.FlashInferMLAManager("kv", torch.device("cpu"), torch.float32, kv, sm_scale=0.1)
    assert attn.force_double_buffer
    w0 = attn._eager_wrapper("main", 0)
    assert attn._eager_wrapper("main", 1) is not w0
    assert attn._eager_wrapper("main", 0) is w0


def test_mla_attention_needs_the_query_heads():
    # defaulted to the one latent KV head, the kernel planned a single head; a cache only
    # stored (an index-key cache) needs none
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=32, max_seq_len=64, page_size=16,
                       max_num_pages=8, layout=KVLayout.MLA, kv_lora_rank=32, qk_rope_head_dim=0)
    with pytest.raises(ValueError, match="num_qo_heads"):
        fm.FlashInferMLAManager("kv", torch.device("cpu"), torch.float32, kv, sm_scale=0.1)


def test_host_kv_lengths_match_the_device_formula():
    """The host plan's lengths (numpy) are the torch formula's, 0 for a row with no pages."""
    page = 16
    pages = torch.tensor([0, 1, 3, 0, 2, 5], dtype=torch.int32)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int32), pages.cumsum(0).to(torch.int32)])
    last = torch.tensor([16, 1, 7, 3, 16, 9], dtype=torch.int32)
    host = fm._kv_lens(indptr, last, page)
    torch_formula = torch.where(pages > 0, (pages - 1).clamp_min(0) * page + last, 0).to(torch.int32)
    assert host.dtype == torch.int32
    assert host.tolist() == torch_formula.tolist() == [0, 1, 39, 0, 32, 73]


def _planned(backend="fa3", graph=True, staged=True, native=True, buffers=None, profiler=False):
    # FlashInfer's staging proxy over the native planner module
    module = types.SimpleNamespace(plan=lambda *a: None)
    if staged:
        module.plan_with_staged_workspace_bytes = lambda *a: (None, 0)
    if native:
        module._module = types.SimpleNamespace(plan=lambda *a: (None, 0))
    bufs = buffers or tuple(torch.zeros(2, dtype=torch.int32) for _ in fm._GRAPH_BUFFERS)
    planned = types.SimpleNamespace(
        _backend=backend, _use_cuda_graph=graph, _use_profiler=profiler, _cached_module=module,
        **dict(zip(fm._GRAPH_BUFFERS, bufs, strict=True)),
    )
    return types.SimpleNamespace(_planned_backend=planned), bufs


def test_direct_plan_only_on_a_checked_fa_graph_backend(monkeypatch):
    """A captured wrapper re-plans directly only where its last plan landed on what the direct
    call reproduces: a checked FlashInfer, fa2/fa3 under a graph, the staged planner over a
    native one, the buffers the wrapper was built on, and heads that divide FlashInfer's query
    tile."""
    monkeypatch.setattr(fm, "_direct_plan_supported", lambda: True)
    wrapper, bufs = _planned()
    assert fm._direct_mla_backend(wrapper, 8, bufs) is wrapper._planned_backend
    other = tuple(torch.zeros(2, dtype=torch.int32) for _ in fm._GRAPH_BUFFERS)
    assert fm._direct_mla_backend(wrapper, 8, other) is None  # not the buffers it was built on
    w, b = _planned("fa2")
    assert fm._direct_mla_backend(w, 16, b) is w._planned_backend
    for case in (dict(backend="trtllm-gen"), dict(graph=False), dict(staged=False), dict(native=False),
                 dict(profiler=True)):
        w, b = _planned(**case)
        assert fm._direct_mla_backend(w, 8, b) is None, case
    assert fm._direct_mla_backend(wrapper, 12, bufs) is None  # 12 heads don't divide 64
    assert fm._direct_mla_backend(types.SimpleNamespace(), 8, bufs) is None  # never planned
    monkeypatch.setattr(fm, "_direct_plan_supported", lambda: False)
    assert fm._direct_mla_backend(wrapper, 8, bufs) is None

