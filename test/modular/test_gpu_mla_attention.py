"""GPU: the FlashInfer MLA attention resource over a ``KVLayout.MLA`` cache vs. a dense
reference, prefill then decode, built and planned through the resource runner. Skipped
without CUDA."""
import numpy as np
import pytest
import torch

from mstar.engine.resources import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    KVLayout,
    KVSpec,
    KVStep,
    PagedKVConfig,
    Segment,
    StepContext,
    StepRunner,
    SubmoduleStep,
    resolve_spec_dependencies,
)
from mstar.engine.resources.base import EngineResourceInfo, build_resource

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = torch.device("cuda")


def _build(specs, device=DEV):
    from mstar.communication.tensors import LocalTransferEngine
    from mstar.engine.resources.kv.transfer import TransferEngineInfo

    by_key = resolve_spec_dependencies(specs)
    resources = {}
    transfer = TransferEngineInfo("local", "local", LocalTransferEngine("localhost"))
    for key, spec in by_key.items():
        info = EngineResourceInfo(device=device, kv_dtype=torch.bfloat16, transfer_engine_info=transfer,
                                  dependencies={d: by_key[d] for d in spec.depends_on()})
        resources[key] = build_resource(spec, info)
    return resources, StepRunner(resources)


def _step(runner, keys_steps, segs, walk):
    step = SubmoduleStep(segments=segs, steps=keys_steps)
    ctx = StepContext(request_ids=[s.request_id for s in segs], graph_walk=walk, slot=0, capture=False)
    step.set_ctx(ctx)
    assert runner.admit(step).ok
    runner.plan(step)
    return step


@pytest.mark.parametrize(
    "heads,lora,rope,page", [(4, 512, 64, 64), (8, 512, 64, 64), (12, 512, 64, 16), (4, 64, 16, 16)])
def test_mla_wrapper_matches_dense_reference(heads, lora, rope, page):
    """FlashInfer's Hopper MLA kernel at the real latent shape (two head counts / page
    sizes) and the torch fallback at a small shape, both against dense attention."""
    torch.manual_seed(0)
    kv_cfg = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=lora + rope, max_seq_len=1024, max_num_pages=64,
                      page_size=page, num_qo_heads=heads, layout=KVLayout.MLA, kv_lora_rank=lora, qk_rope_head_dim=rope)
    scale = (128 + rope) ** -0.5
    specs = [
        KVSpec(resource_key="kv", nodes={"n"}, config=kv_cfg),
        AttentionSpec(resource_key="attn", nodes={"n"},
                      config=AttentionConfig(kv_cache="kv", backend=AttnBackend.FLASHINFER_MLA, sm_scale=scale)),
    ]
    res, runner = _build(specs)
    kv, attn = res["kv"], res["attn"]
    runner.ingest_request("a")
    runner.ingest_request("b")
    lens = [37, 5]
    t = sum(lens)
    step = _step(runner, {"kv": KVStep(), "attn": AttentionStep(causal=True)},
                 [Segment("a", "main", lens[0]), Segment("b", "main", lens[1])], "prefill")
    latent = torch.randn(t, lora + rope, device=DEV, dtype=torch.bfloat16)
    q_lat = torch.randn(t, heads, lora, device=DEV, dtype=torch.bfloat16)
    q_pe = torch.randn(t, heads, rope, device=DEV, dtype=torch.bfloat16)
    kv.set_default_layer_idx(0)
    attn.set_default_layer_idx(0)
    kv.set_default_label("main")
    attn.set_default_label("main")
    kv.write_kv(latent)
    out = attn.run(q_lat, kv_cache_layer=kv.layer_view(), q_pe=q_pe)
    runner.commit(step)

    def dense(ql, qp, lat):
        c, kp = lat.float().split([lora, rope], dim=-1)
        s = (torch.einsum("qhl,kl->hqk", ql.float(), c) + torch.einsum("qhr,kr->hqk", qp.float(), kp)) * scale
        n, m = ql.shape[0], lat.shape[0]
        mask = torch.arange(m, device=DEV)[None, :] <= (torch.arange(n, device=DEV)[:, None] + (m - n))
        s = s.masked_fill(~mask[None], float("-inf"))
        return torch.einsum("hqk,kl->qhl", torch.softmax(s, -1), c)

    ref_a = dense(q_lat[: lens[0]], q_pe[: lens[0]], latent[: lens[0]])
    ref_b = dense(q_lat[lens[0]:], q_pe[lens[0]:], latent[lens[0]:])
    torch.testing.assert_close(out[: lens[0]].float(), ref_a, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out[lens[0]:].float(), ref_b, rtol=2e-2, atol=2e-2)
    # decode: one new token per request against the resident context
    step2 = _step(runner, {"kv": KVStep(), "attn": AttentionStep(causal=True)},
                  [Segment("a", "main", 1), Segment("b", "main", 1)], "decode")
    lat2 = torch.randn(2, lora + rope, device=DEV, dtype=torch.bfloat16)
    ql2 = torch.randn(2, heads, lora, device=DEV, dtype=torch.bfloat16)
    qp2 = torch.randn(2, heads, rope, device=DEV, dtype=torch.bfloat16)
    kv.write_kv(lat2)
    out2 = attn.run(ql2, kv_cache_layer=kv.layer_view(), q_pe=qp2)
    runner.commit(step2)
    ref2a = dense(ql2[:1], qp2[:1], torch.cat([latent[: lens[0]], lat2[:1]]))
    ref2b = dense(ql2[1:], qp2[1:], torch.cat([latent[lens[0]:], lat2[1:]]))
    torch.testing.assert_close(out2[:1].float(), ref2a, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out2[1:].float(), ref2b, rtol=2e-2, atol=2e-2)


def test_captured_plan_takes_rows_that_share_a_prefix():
    """Rows that matched one cached prefix all name its pages, so a step can name
    more page ids than the pool holds: 4 rows x the same 6 pages, a pool of 8.
    The captured kv_indices buffer was sized to the pool (8 + 4 rows)."""
    from mstar.engine.resources.attn import flashinfer_mla as fm
    from mstar.engine.resources.base import BucketKey
    from mstar.engine.resources.step import SlotLease

    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=576, max_seq_len=128, page_size=16,
                       max_num_pages=8, num_qo_heads=16, layout=KVLayout.MLA,
                       kv_lora_rank=512, qk_rope_head_dim=64)
    attn = fm.FlashInferMLAManager("kv", DEV, torch.bfloat16, kv, sm_scale=0.1)
    if not attn.uses_kernel:
        pytest.skip("no FlashInfer MLA kernel")
    wrapper = attn._cg_wrapper(SlotLease(slot=0, bucket=BucketKey("decode", bs=4, num_tokens=4)), "main", num_rows=4)
    pages = torch.arange(6, dtype=torch.int32)
    wrapper.plan(
        qo_indptr=torch.arange(5, dtype=torch.int32),
        paged_kv_indptr=torch.arange(0, 25, 6, dtype=torch.int32),
        paged_kv_indices=pages.repeat(4),
        paged_kv_last_page_len=torch.full((4,), 16, dtype=torch.int32),
    )


LORA, PAGE, POOL = 512, 64, 128


def _captured_wrapper(heads, rope, rows):
    from mstar.engine.resources.attn import flashinfer_mla as fm
    from mstar.engine.resources.attn.workspace import Workspace

    if not fm.flashinfer_mla_supports(LORA, rope):
        pytest.skip("no FlashInfer MLA kernel")
    if not fm._direct_plan_supported():
        pytest.skip("the direct plan is checked on another FlashInfer version")
    ws = Workspace(torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV), "test")
    return fm.FlashInferMLAWrapper(
        ws, num_qo_heads=heads, kv_lora_rank=LORA, qk_rope_head_dim=rope, page_size=PAGE,
        sm_scale=(128 + 64) ** -0.5, batch_size=rows, max_num_pages=POOL, device=DEV, use_cuda_graph=True,
    )


def _mla_step(rng, rows, q_len):
    """A step's host plan: each row q_len queries at the end of q_len..700 keys, pages shuffled."""
    lens = rng.integers(q_len, 700, rows)
    pages = -(-lens // PAGE)
    t = torch.from_numpy
    batch = dict(
        qo_indptr=t(np.arange(0, rows * q_len + 1, q_len, dtype=np.int32)),
        paged_kv_indptr=t(np.concatenate(([0], np.cumsum(pages))).astype(np.int32)),
        paged_kv_indices=t(rng.permutation(POOL)[: int(pages.sum())].astype(np.int32)),
        paged_kv_last_page_len=t((lens - (pages - 1) * PAGE).astype(np.int32)),
    )
    return batch, lens


def _count_direct(wrapper):
    taken = []
    plan_direct = wrapper._plan_direct

    def counted(*args):
        taken.append(plan_direct(*args))
        return taken[-1]

    wrapper._plan_direct = counted
    return taken


@pytest.mark.parametrize("heads,rope,q_len", [(8, 64, 1), (16, 0, 1), (64, 64, 1), (8, 64, 4), (16, 0, 3)])
def test_direct_plan_matches_flashinfers_plan(heads, rope, q_len):
    """A captured wrapper's later plans call FlashInfer's planner directly: decode and MTP-verify
    steps at GLM's per-rank head counts plan, stage and attend as FlashInfer's own plan does."""
    rng = np.random.default_rng(heads + rope + q_len)
    rows = 8
    full, direct = _captured_wrapper(heads, rope, rows), _captured_wrapper(heads, rope, rows)
    taken = _count_direct(direct)
    cache = (torch.randn(POOL, PAGE, LORA + rope, device=DEV) * 0.5).to(torch.bfloat16)
    for _ in range(12):
        batch, _ = _mla_step(rng, rows, q_len)
        full._direct_key = None  # FlashInfer's plan, every step
        full.plan(dtype=torch.bfloat16, **batch)
        direct.plan(dtype=torch.bfloat16, **batch)
        assert list(full.attn_wrapper._plan_info) == list(direct.attn_wrapper._plan_info)
        for name in ("_qo_indptr_buf", "_kv_indptr_buf", "_kv_len_buf"):
            assert torch.equal(getattr(full, name), getattr(direct, name)), name
        n = batch["paged_kv_indices"].numel()
        assert torch.equal(full._kv_indices_buf[:n], direct._kv_indices_buf[:n])
        q = torch.randn(rows * q_len, heads, LORA + rope, device=DEV).to(torch.bfloat16)
        q_nope, q_pe = q[..., :LORA].contiguous(), q[..., LORA:].contiguous()
        assert torch.equal(full.run(q_nope, q_pe, cache), direct.run(q_nope, q_pe, cache))
    assert taken == [True] * 11  # a wrapper's first plan is FlashInfer's


def test_a_replay_attends_the_direct_plan():
    """A graph captured over a wrapper replays each later direct plan: the same bits as a graph
    over a wrapper FlashInfer re-plans, and the dense attention of each row's current keys."""
    heads, rope, rows = 16, 64, 4
    rng = np.random.default_rng(1)
    full, direct = _captured_wrapper(heads, rope, rows), _captured_wrapper(heads, rope, rows)
    taken = _count_direct(direct)
    cache = (torch.randn(POOL, PAGE, LORA + rope, device=DEV) * 0.5).to(torch.bfloat16)
    batch, _ = _mla_step(rng, rows, 1)
    full.plan(dtype=torch.bfloat16, **batch)
    direct.plan(dtype=torch.bfloat16, **batch)
    q_nope = torch.zeros(rows, heads, LORA, device=DEV, dtype=torch.bfloat16)
    q_pe = torch.zeros(rows, heads, rope, device=DEV, dtype=torch.bfloat16)
    graphs, outs = [], []
    for w in (full, direct):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            w.run(q_nope, q_pe, cache)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs.append(w.run(q_nope, q_pe, cache))
        graphs.append(g)
    for _ in range(6):
        batch, lens = _mla_step(rng, rows, 1)
        full._direct_key = None
        full.plan(dtype=torch.bfloat16, **batch)
        direct.plan(dtype=torch.bfloat16, **batch)
        q_nope.copy_(torch.randn(q_nope.shape, device=DEV))
        q_pe.copy_(torch.randn(q_pe.shape, device=DEV))
        for g in graphs:
            g.replay()
        assert torch.equal(outs[0], outs[1])
        indptr, indices = batch["paged_kv_indptr"], batch["paged_kv_indices"]
        for r in range(rows):
            pages = indices[indptr[r]:indptr[r + 1]].to(DEV, torch.long)
            keys = cache.index_select(0, pages).reshape(-1, LORA + rope)[: lens[r]].float()
            ckv, kpe = keys.split([LORA, rope], dim=-1)
            scores = (ckv @ q_nope[r].float().T + kpe @ q_pe[r].float().T) * direct.sm_scale  # [keys, heads]
            ref = torch.softmax(scores, dim=0).T @ ckv
            torch.testing.assert_close(outs[1][r].float(), ref, rtol=2e-2, atol=2e-2)
    assert taken == [True] * 6


def test_direct_plan_leaves_what_it_cannot_repeat_to_flashinfer():
    """Another row count, non-int32 host arrays, a work list that may pass the planner's
    arrays: the direct call declines with nothing changed, and ``plan`` asks FlashInfer."""
    w = _captured_wrapper(8, 64, 2)
    batch, _ = _mla_step(np.random.default_rng(2), 2, 1)
    w.plan(dtype=torch.bfloat16, **batch)
    assert w._direct is not None
    info = list(w.attn_wrapper._plan_info)
    i32 = torch.int32
    kv_indptr, indices = torch.tensor([0, 1, 2], dtype=i32), torch.tensor([3, 4], dtype=i32)
    for qo, kvp in (
        (torch.tensor([0, 70000, 140000], dtype=i32), kv_indptr),  # 140k queries x 8 heads
        (torch.tensor([0, 1, 2, 3], dtype=i32), torch.tensor([0, 1, 2, 3], dtype=i32)),  # 3 rows
        (torch.tensor([0, 1, 2]), kv_indptr),  # int64
    ):
        assert not w._plan_direct(qo, kvp, indices, torch.full((kvp.numel() - 1,), 5, dtype=i32), True)
    assert list(w.attn_wrapper._plan_info) == info
