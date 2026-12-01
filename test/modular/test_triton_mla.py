"""The Triton MLA backend (``attn/triton_mla.py``) and how ``AUTO`` picks the MLA kernels.

The staging is host work and runs anywhere. The kernel runs here twice: under Triton's
interpreter on the CPU at small shapes (a copy of the module loaded with ``TRITON_INTERPRET=1``),
and on whatever GPU torch drives at GLM's shapes, eager and captured. Both against MLA over
each request's own latents, causal from the row's end, with non-finite values planted past each
row's length and in the sink page.
"""

import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from mstar import platforms
from mstar.engine.resources.attn import triton_mla
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    mla_backend,
)
from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager
from mstar.engine.resources.attn.triton_mla import (
    MAX_DECODE_QUERIES,
    TritonMLAManager,
    head_blocking,
    segments_for,
    tile_size,
    uniform_rows,
)
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.plan import (
    SINK_PAGE,
    KVPlanOutput,
    KVPlanOutputs,
    SequenceView,
    build_paged_indptrs,
)
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform

CPU = torch.device("cpu")
# a real install: test/modular/conftest.py stands a stub in for a missing triton, which a child
# process wouldn't have
needs_triton = pytest.mark.skipif(
    not (triton_mla._HAS_TRITON and getattr(sys.modules.get("triton"), "__file__", None)),
    reason="the kernel needs triton")


@pytest.fixture(autouse=True)
def cpu_process(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)


def mla_config(rank=32, rope=16, heads=4, page=64, pool=16, max_seq_len=512, **kw) -> PagedKVConfig:
    return PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=rank + rope, num_qo_heads=heads,
        max_seq_len=max_seq_len, max_num_pages=pool, page_size=page, layout=KVLayout.MLA,
        kv_lora_rank=rank, qk_rope_head_dim=rope, **kw,
    )


def manager(device=CPU, dtype=torch.bfloat16, scale=0.125, **kw) -> TritonMLAManager:
    return TritonMLAManager("kv", device, dtype, mla_config(**kw), sm_scale=scale)


def view(rid, pages, length, to_compute) -> SequenceView:
    return SequenceView(request_id=rid, label="main", page_idxs=pages, length=length, to_compute=to_compute)


def context(views, page, lease=None, preplan=False, slot=0) -> StepContext:
    ctx = StepContext(
        request_ids=[v.request_id for v in views], graph_walk="w", slot=slot, capture=False,
        is_preplan=preplan, slot_lease=lease,
    )
    ctx.plan_results = {"kv": KVPlanOutputs(
        {"main": KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, page), views=views)},
    )}
    return ctx


def lease(bs, tokens, slot=0) -> SlotLease:
    return SlotLease(slot=slot, bucket=BucketKey(graph_walk="w", bs=bs, num_tokens=tokens))


def reference(q_nope, q_pe, layer, views, scale):
    """MLA over each request's own latents, the queries the row's last; float32."""
    rank = q_nope.shape[-1]
    out, start = [], 0
    for v in views:
        keys = layer[torch.tensor(v.page_idxs, device=layer.device)].reshape(-1, layer.shape[-1])[: v.length].float()
        n = v.to_compute
        q = torch.cat((q_nope[start:start + n], q_pe[start:start + n]), dim=-1).float()
        s = torch.einsum("qhd,kd->hqk", q, keys) * scale
        seen = torch.arange(v.length, device=layer.device)[None, :] <= (
            torch.arange(n, device=layer.device)[:, None] + (v.length - n))
        p = torch.softmax(s.masked_fill(~seen[None], float("-inf")), dim=-1)
        out.append(torch.einsum("hqk,kd->qhd", p, keys[:, :rank]))
        start += n
    return torch.cat(out)


def poisoned_layer(pool, page, latent, views, dtype, device, seed=0):
    """A layer of random latents, NaN in the sink page and past each row's length in its last page
    (what a recycled page may hold)."""
    g = torch.Generator(device=device).manual_seed(seed)
    layer = torch.randn(pool, page, latent, generator=g, device=device).to(dtype)
    layer[SINK_PAGE] = float("nan")
    for v in views:
        tail = v.length % page
        if tail:
            layer[v.page_idxs[-1], tail:] = float("nan")
    return layer


# --- host side --------------------------------------------------------------------


@pytest.mark.parametrize("page, tile", [(128, 32), (64, 32), (48, 16), (16, 16), (24, None), (8, None)])
def test_a_tile_never_spans_two_pages(page, tile):
    assert tile_size(page) == tile


@pytest.mark.parametrize("heads, blocking", [(8, (8, 2, 1)), (64, (16, 1, 4)), (4, (4, 4, 1)), (6, (8, 2, 1))])
def test_head_blocking_holds_sixteen_rows(heads, blocking):
    assert head_blocking(heads) == blocking


def test_decode_segments_fill_the_gpu_and_stop_at_the_rows_tiles():
    assert segments_for(programs=1, max_tiles=64, cu_count=304) == 32
    assert segments_for(programs=96, max_tiles=64, cu_count=304) == 16
    assert segments_for(programs=2000, max_tiles=64, cu_count=304) == 1
    assert segments_for(programs=1, max_tiles=3, cu_count=304) == 4


@pytest.mark.parametrize("qo, uniform", [([0, 1, 2, 3], True), ([0, 3, 6], True), ([0, 2, 3], False), ([0], False)])
def test_uniform_rows(qo, uniform):
    assert uniform_rows(np.array(qo)) is uniform


def test_an_eager_step_stages_pages_and_picks_segments_only_for_decode():
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3, 5], 100, 100), view("b", [7], 40, 1)], 64))
    plan, segments = m._current_plans["main"]
    assert segments == 1
    assert plan.cu_seqlens_q.tolist() == [0, 100, 101] and plan.seqused_k.tolist() == [100, 40]
    assert plan.block_table[0, :3].tolist() == [3, 5, SINK_PAGE] and plan.block_table[1, :2].tolist() == [7, SINK_PAGE]
    m.plan(AttentionStep(), context([view("a", [3, 5], 100, 1), view("b", [7], 40, 1)], 64))
    assert m._current_plans["main"].segments > 1


def test_a_captured_decode_bucket_pins_its_grid_and_buffers():
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 5, 1), view("pad", [SINK_PAGE], 1, 1)], 64, lease(2, 2)))
    plan, segments = m._current_plans["main"]
    assert (plan.max_seqlen_q, plan.max_seqlen_k) == (1, 512) and segments > 1
    assert plan.block_table.shape == (2, 512 // 64 + 1)
    address = plan.block_table.data_ptr()
    m.plan(AttentionStep(), context([view("a", [3, 4], 70, 1), view("b", [6], 9, 1)], 64, lease(2, 2)))
    plan, again = m._current_plans["main"]
    assert plan.block_table.data_ptr() == address and again == segments
    assert plan.seqused_k.tolist() == [70, 9]


def test_a_packed_bucket_takes_one_segment_whatever_its_rows_hold():
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 32, 32), view("b", [4], 32, 32)], 64, lease(2, 64)))
    assert m._current_plans["main"].segments == 1
    m.plan(AttentionStep(), context([view("a", [3], 50, 50), view("b", [4], 14, 14)], 64, lease(2, 64)))
    plan, segments = m._current_plans["main"]
    assert segments == 1 and plan.max_seqlen_q == 64


def test_a_decode_bucket_replays_any_split_of_its_tokens():
    """The rows' query counts are read on device, so an MTP bucket replays blocks of any size."""
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 9, 4), view("b", [4], 9, 4)], 64, lease(2, 8)))
    first = m._current_plans["main"].segments
    m.plan(AttentionStep(), context([view("a", [3], 9, 2), view("b", [4], 9, 2)], 64, lease(2, 8)))
    assert m._current_plans["main"].segments == first


def test_preplan_is_promoted():
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 5, 1)], 64, lease(1, 1), preplan=True, slot=1))
    assert m._preplanned and not m._current_plans
    m.plan(AttentionStep(), context([view("a", [3], 5, 1)], 64, lease(1, 1), slot=1))
    assert not m._preplanned and "main" in m._current_plans


def test_what_the_kernel_cannot_do_is_refused():
    m = manager()
    with pytest.raises(ValueError, match="context_only"):
        m.plan(AttentionStep(context_only=True), context([view("a", [3], 5, 1)], 64))
    with pytest.raises(ValueError, match="causal"):
        m.plan(AttentionStep(causal=False), context([view("a", [3], 5, 4)], 64))
    m.plan(AttentionStep(causal=False), context([view("a", [3], 5, 1)], 64))
    with pytest.raises(NotImplementedError, match="log-sum-exp"):
        m.run(torch.zeros(1, 4, 32), kv_cache_layer=torch.zeros(16, 64, 48), q_pe=torch.zeros(1, 4, 16),
              return_lse=True)


@pytest.mark.parametrize("kw, match", [
    (dict(rope=8), "qk_rope_head_dim 8"),
    (dict(rank=48), "kv_lora_rank 48"),
    (dict(page=24), "page_size 24"),
])
def test_a_cache_the_kernel_cannot_read_is_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        manager(**kw)


def test_decode_queries_bound():
    assert MAX_DECODE_QUERIES >= 4, "an MTP verify block of 3 drafts is a decode step"


# --- AUTO over an MLA cache --------------------------------------------------------


def info(config: PagedKVConfig, device=CPU) -> EngineResourceInfo:
    spec = KVSpec(resource_key="kv", nodes={"node"}, config=config)
    return EngineResourceInfo(device=device, kv_dtype=torch.bfloat16, dependencies={"kv": spec})


def mla_spec(backend=AttnBackend.AUTO) -> AttentionSpec:
    return AttentionSpec(resource_key="attn", nodes={"node"},
                         config=AttentionConfig(kv_cache="kv", backend=backend, sm_scale=0.125))


@pytest.mark.parametrize("platform, device, expected", [
    (CpuPlatform, "cpu", AttnBackend.FLASHINFER_MLA),
    (CudaPlatform, "cuda", AttnBackend.FLASHINFER_MLA),
    (RocmPlatform, "cuda", AttnBackend.TRITON_MLA),
    # a CPU resource in a process that sees an AMD GPU keeps FlashInfer's torch fallback
    (RocmPlatform, "cpu", AttnBackend.FLASHINFER_MLA),
])
def test_auto_over_an_mla_cache_is_the_devices_mla_kernel(monkeypatch, platform, device, expected):
    monkeypatch.setattr(platforms, "resolve_platform", platform)
    assert mla_backend(torch.device(device)) is expected


@pytest.mark.parametrize("platform", [CpuPlatform, RocmPlatform])
def test_auto_builds_flashinfer_mla_on_a_cpu_device(monkeypatch, platform):
    monkeypatch.setattr(platforms, "resolve_platform", platform)
    assert type(AttentionManager.build(mla_spec(), info(mla_config()))) is FlashInferMLAManager


def test_triton_mla_named_for_a_cpu_resource_is_refused():
    with pytest.raises(ValueError, match="runs on a GPU"):
        AttentionManager.build(mla_spec(AttnBackend.TRITON_MLA), info(mla_config()))


def test_triton_mla_builds_for_a_gpu_resource(monkeypatch):
    """The builder's path to the manager: the pool's dtype and the spec's scale reach it (the
    constructor allocates nothing, so a GPU-less host builds it)."""
    monkeypatch.setattr(triton_mla, "_cu_count", lambda device: 1)
    m = AttentionManager.build(mla_spec(AttnBackend.TRITON_MLA), info(mla_config(), torch.device("cuda")))
    assert type(m) is TritonMLAManager
    assert (m._dtype, m._scale, m._device) == (torch.bfloat16, 0.125, torch.device("cuda"))


def test_a_row_with_no_pages_attends_nothing():
    """kernel_rows gives a page-less row one key (the sink's); MLA gives it none."""
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 5, 1), view("b", [], 0, 1)], 64))
    plan = m._current_plans["main"].staged
    assert plan.seqused_k.tolist() == [5, 0] and plan.block_table[1, 0].item() == SINK_PAGE


def test_triton_mla_refuses_a_context_parallel_pool():
    with pytest.raises(ValueError, match="context-parallel"):
        AttentionManager.build(mla_spec(AttnBackend.TRITON_MLA), info(mla_config(context_parallel=True)))


# --- the kernel ---------------------------------------------------------------------


MIXES = {
    "prefill": [(0, 37), (0, 70)],
    "extend": [(60, 9), (64, 64), (10, 3)],
    "decode": [(c, 1) for c in (0, 31, 32, 63, 64, 65, 130)],
    "mtp": [(c, 3) for c in (0, 40, 64)],
}


def _views(mix, page, pool):
    free = list(range(1, pool))
    np.random.default_rng(1).shuffle(free)
    out = []
    for i, (ctx, new) in enumerate(mix):
        n = ctx + new
        out.append(view(str(i), [int(free.pop()) for _ in range(-(-n // page))], n, new))
    return out


def _run(module, views, page, pool, heads, rank, rope, dtype, device, segments, scale=None):
    """The views' rows, then a row with no keys (its sink-page table and NaN sink must not reach
    its zero output); returns (out, reference) over every token."""
    scale = scale or 1 / math.sqrt(rank)
    rows = len(views) + 1
    ip = build_paged_indptrs(views, page)
    kv_indptr = ip.paged_kv_indptr.numpy()
    width = int(np.diff(kv_indptr).max()) + 1
    table = torch.full((rows, width), SINK_PAGE, dtype=torch.int32)
    for i in range(rows - 1):
        table[i, : kv_indptr[i + 1] - kv_indptr[i]] = ip.paged_kv_indices[kv_indptr[i]:kv_indptr[i + 1]]
    cu_q = torch.cat((ip.qo_indptr, ip.qo_indptr[-1:] + 1)).to(torch.int32)
    lens = torch.tensor([v.length for v in views] + [0], dtype=torch.int32)
    tokens = int(cu_q[-1])
    layer = poisoned_layer(pool, page, rank + rope, views, dtype, device)
    q_nope = torch.randn(tokens, heads, rank, device=device).to(dtype)
    q_pe = torch.randn(tokens, heads, rope, device=device).to(dtype)
    out = torch.empty(tokens, heads, rank, dtype=dtype, device=device)
    module.mla_attention(q_nope, q_pe if rope else None, layer, table.to(device), lens.to(device), cu_q.to(device),
                         out, num_rows=rows, scale=scale, page_size=page, segments=segments)
    ref = torch.cat((reference(q_nope, q_pe, layer, views, scale), torch.zeros(1, heads, rank, device=device)))
    return out, ref


# (heads, rope, page, segments): one head block or several, a rope part or none, tiles of 32 or 16
INTERPRETED = [(4, 16, 64, 1), (4, 16, 64, 4), (4, 0, 32, 1), (32, 16, 16, 2), (6, 0, 64, 1)]


def _interpreted_cases():
    """Every interpreter case; run in a process that imported triton with TRITON_INTERPRET=1 (the
    language's own jit helpers are built at import)."""
    for heads, rope, page, segments in INTERPRETED:
        for mix, pairs in MIXES.items():
            if segments > 1 and mix in ("prefill", "extend"):
                continue  # segments split decode steps
            views = _views(pairs, page, 64)
            out, ref = _run(triton_mla, views, page, 64, heads, 32, rope, torch.float32, CPU, segments)
            case = (heads, rope, page, segments, mix)
            assert torch.isfinite(out).all(), case
            err = (out - ref).abs().max().item()
            assert torch.allclose(out, ref, atol=2e-4, rtol=2e-4), f"{case}: max abs error {err}"
    print("interpreted cases passed")


@needs_triton
def test_the_kernel_under_the_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    run = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, timeout=1200,
                         check=False)
    assert run.returncode == 0 and "passed" in run.stdout, run.stdout[-4000:] + run.stderr[-4000:]


# --- on a GPU ------------------------------------------------------------------------

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and triton_mla._HAS_TRITON), reason="needs a GPU")
DEV = torch.device("cuda")


@gpu
@pytest.mark.parametrize("mix", list(MIXES) + ["long"])
@pytest.mark.parametrize("heads, rope", [(8, 64), (8, 0), (64, 64), (16, 0)])
def test_glm_shapes_on_the_gpu(mix, heads, rope):
    """GLM-5.2 (rope 64) and GLM-5.3-Flash (NoPE) at TP8 (8 heads) and TP1 (64), page 128."""
    page, pool = 128, 64
    pairs = MIXES[mix] if mix != "long" else [(2000, 1), (1500, 4), (0, 1500), (1023, 1)]
    views = _views(pairs, page, pool)
    decode = all(n == pairs[0][1] for _, n in pairs) and pairs[0][1] <= MAX_DECODE_QUERIES
    for segments in ((1, 8) if decode else (1,)):
        out, ref = _run(triton_mla, views, page, pool, heads, 512, rope, torch.bfloat16, DEV, segments,
                        scale=256 ** -0.5)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@gpu
@pytest.mark.parametrize("rope", [64, 0])
def test_a_captured_decode_replays_other_rows(rope):
    """Capture one decode bucket through the manager, then replay it over other requests."""
    heads, rank, page, pool = 8, 512, 128, 48
    m = manager(DEV, rank=rank, rope=rope, heads=heads, page=page, pool=pool, max_seq_len=4096, scale=256 ** -0.5)
    bs = 4
    pad = [view(f"p{i}", [SINK_PAGE], 1, 1) for i in range(bs)]
    m.plan(AttentionStep(), context(pad, page, lease(bs, bs)))
    layer = torch.randn(pool, page, rank + rope, device=DEV, dtype=torch.bfloat16)
    q_nope = torch.zeros(bs, heads, rank, device=DEV, dtype=torch.bfloat16)
    q_pe = torch.zeros(bs, heads, rope, device=DEV, dtype=torch.bfloat16)
    m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    for pairs in ([(5, 1), (300, 1), (2000, 1), (127, 1)], [(0, 1), (128, 1), (129, 1), (4000, 1)]):
        views = _views(pairs, page, pool)
        layer.copy_(poisoned_layer(pool, page, rank + rope, views, layer.dtype, DEV, seed=pairs[-1][0]))
        m.plan(AttentionStep(), context(views, page, lease(bs, bs)))
        q_nope.copy_(torch.randn_like(q_nope))
        q_pe.copy_(torch.randn_like(q_pe))
        graph.replay()
        torch.testing.assert_close(out.float(), reference(q_nope, q_pe, layer, views, m._scale),
                                   atol=2e-2, rtol=2e-2)


if __name__ == "__main__":  # test_the_kernel_under_the_interpreter's child process
    _interpreted_cases()
