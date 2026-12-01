"""Gemma 4's GPU-only paths, on CUDA: FlashInfer's paged prefill and decode at head dim 512 (the
global layers'), on the kernel M* picks for it, against an fp32 reference at Gemma's scale 1,
with and without its sliding window, over KV long enough to split; the sliding layers' image
blocks, planned by the attention manager, against transformers' mask; and the 26B-A4B's routed
experts on the fused Triton MoE (gelu, fp32 routing weights) against the per-expert reference loop."""
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer and the fused MoE need a GPU")

DEVICE = "cuda"
NQ, NKV, PAGE = 8, 2, 16
# bf16 output against an fp32 reference: about one bf16 step at |out| ~ 2 (256 measures the same)
ATOL = 0.03


def _reference(q, k, v, window):
    """``q``'s rows are the last of ``k``'s; causal, and within ``window`` when there is one."""
    t, s = q.shape[0], k.shape[0]
    qf, kf, vf = (x.float().transpose(0, 1) for x in (q, k, v))
    kf, vf = kf.repeat_interleave(NQ // NKV, 0), vf.repeat_interleave(NQ // NKV, 0)
    qpos = torch.arange(s - t, s, device=DEVICE)[:, None]
    kpos = torch.arange(s, device=DEVICE)[None, :]
    mask = kpos <= qpos
    if window is not None:
        mask &= kpos > qpos - window
    return F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mask, scale=1.0).transpose(0, 1)


def _paged(kv_lens, head_dim, page=PAGE, kv_heads=NKV):
    """A paged cache holding each request's random K/V in its own run of pages."""
    pages = [-(-n // page) for n in kv_lens]
    cache = torch.zeros(sum(pages), 2, page, kv_heads, head_dim, dtype=torch.bfloat16, device=DEVICE)
    ks, vs, indptr, last, first = [], [], [0], [], 0
    for n, p in zip(kv_lens, pages, strict=True):
        k, v = (torch.randn(n, kv_heads, head_dim, dtype=torch.bfloat16, device=DEVICE) for _ in range(2))
        for i, x in enumerate((k, v)):
            padded = torch.zeros(p * page, kv_heads, head_dim, dtype=torch.bfloat16, device=DEVICE)
            padded[:n] = x
            cache[first:first + p, i] = padded.view(p, page, kv_heads, head_dim)
        ks.append(k)
        vs.append(v)
        indptr.append(indptr[-1] + p)
        last.append(n - (p - 1) * page)
        first += p
    i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=DEVICE)  # noqa: E731
    return cache, ks, vs, i32(indptr), torch.arange(first, dtype=torch.int32, device=DEVICE), i32(last)


@pytest.mark.parametrize("window", [None, 64])
@pytest.mark.parametrize("head_dim", [256, 512])
def test_paged_prefill_at_gemmas_head_dims(head_dim, window):
    flashinfer = pytest.importorskip("flashinfer")
    from mstar.engine.resources.attn.wrappers import flashinfer_kernel_for_head_dim

    torch.manual_seed(0)
    qo_lens, kv_lens = [37, 300], [37, 1500]
    cache, ks, vs, kv_indptr, indices, last = _paged(kv_lens, head_dim)
    qs = [torch.randn(n, NQ, head_dim, dtype=torch.bfloat16, device=DEVICE) for n in qo_lens]
    qo_indptr = torch.tensor([0, *torch.tensor(qo_lens).cumsum(0).tolist()], dtype=torch.int32, device=DEVICE)
    workspace = torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace, "NHD", backend=flashinfer_kernel_for_head_dim("auto", head_dim),
    )
    wrapper.plan(
        qo_indptr, kv_indptr, indices, last, NQ, NKV, head_dim, PAGE, causal=True, sm_scale=1.0,
        q_data_type=torch.bfloat16, window_left=-1 if window is None else window - 1,
    )
    out = wrapper.run(torch.cat(qs), cache)
    for i, (q, k, v) in enumerate(zip(qs, ks, vs, strict=True)):
        got = out[qo_indptr[i]:qo_indptr[i + 1]].float()
        torch.testing.assert_close(got, _reference(q, k, v, window), rtol=0, atol=ATOL)


@pytest.mark.parametrize("tensor_cores", [False, True])
@pytest.mark.parametrize("window", [None, 64])
@pytest.mark.parametrize("head_dim", [256, 512])
def test_paged_decode_at_gemmas_head_dims(head_dim, window, tensor_cores):
    flashinfer = pytest.importorskip("flashinfer")

    torch.manual_seed(0)
    # long enough that the decode splits the KV and merges the partial states
    kv_lens = [5, 700, 4000]
    cache, ks, vs, kv_indptr, indices, last = _paged(kv_lens, head_dim)
    q = torch.randn(len(kv_lens), NQ, head_dim, dtype=torch.bfloat16, device=DEVICE)
    workspace = torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", use_tensor_cores=tensor_cores)
    wrapper.plan(
        kv_indptr, indices, last, NQ, NKV, head_dim, PAGE, sm_scale=1.0,
        q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        window_left=-1 if window is None else window - 1,
    )
    out = wrapper.run(q, cache)
    for i, (k, v) in enumerate(zip(ks, vs, strict=True)):
        torch.testing.assert_close(out[i:i + 1].float(), _reference(q[i:i + 1], k, v, window), rtol=0, atol=ATOL)


def _blocks_reference(q, k, v, before, blocks, window):
    """transformers' sliding mask for an image prompt, AND(window, OR(causal, same image)), over ``q``, the
    last of ``k``'s rows, which keep ``before`` keys ahead of them; ``blocks`` are (start, end) in the
    queries."""
    n = q.shape[0]
    qpos = torch.arange(before, before + n, device=DEVICE)[:, None]
    kpos = torch.arange(k.shape[0], device=DEVICE)[None, :]
    block = torch.full((k.shape[0],), -1, device=DEVICE)
    for i, (s, e) in enumerate(blocks):
        block[before + s:before + e] = i
    same = (block[before:, None] == block[None, :]) & (block[before:, None] >= 0)
    mask = ((kpos <= qpos) | same) & (kpos > qpos - window)
    qf, kf, vf = (x.float().transpose(0, 1) for x in (q, k, v))
    kf, vf = kf.repeat_interleave(q.shape[1] // k.shape[1], 0), vf.repeat_interleave(q.shape[1] // k.shape[1], 0)
    return F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mask, scale=1.0).transpose(0, 1)


def _attend_with_blocks(backend, rows, window, page, q_heads, kv_heads, head_dim=256):
    """The attention manager over a one-layer windowed pool, planning a step of ``rows`` (keys kept before
    the step, its queries, its blocks) with their blocks, run; each row's output beside transformers'."""
    from mstar.engine.resources.attn.base import AttentionManager
    from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep
    from mstar.engine.resources.base import EngineResourceInfo
    from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig
    from mstar.engine.resources.kv.plan import KVPlanOutput, SequenceView, build_paged_indptrs
    from mstar.engine.resources.spec import resolve_spec_dependencies
    from mstar.engine.resources.step import Segment, StepContext

    torch.manual_seed(0)
    kv_lens = [before + n for before, n, _ in rows]
    cache, ks, vs, kv_indptr, indices, _ = _paged(kv_lens, head_dim, page, kv_heads)
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
        num_layers=1, num_qo_heads=q_heads, num_kv_heads=kv_heads, head_dim=head_dim, max_seq_len=32768,
        page_size=page, max_num_pages=cache.shape[0],
    ))
    spec = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
        "kv", flashinfer_backend=backend, sliding_window=window, layers=(0,), sm_scale=1.0,
    ))
    resolve_spec_dependencies([kv, spec])
    manager = AttentionManager.build(spec, EngineResourceInfo(
        device=torch.device(DEVICE), dependencies={"kv": kv}, kv_dtype=torch.bfloat16,
    ))
    bounds = kv_indptr.tolist()
    views = [
        SequenceView(f"r{i}", "main", indices[bounds[i]:bounds[i + 1]].tolist(), before + n, n)
        for i, (before, n, _) in enumerate(rows)
    ]
    blocks = {(f"r{i}", "main"): b for i, (_, _, b) in enumerate(rows) if b}
    step = AttentionStep(segments=tuple(Segment(v.request_id, "main", v.to_compute) for v in views), blocks=blocks)
    manager.plan(step, StepContext(
        tuple(v.request_id for v in views), "prefill_vision", 0, False,
        plan_results={"kv": {"main": KVPlanOutput(build_paged_indptrs(views, page), views)}},
    ))
    qs = [torch.randn(n, q_heads, head_dim, dtype=torch.bfloat16, device=DEVICE) for _, n, _ in rows]
    q = torch.cat(qs)
    out = manager.run(q, "main", cache)
    start, pairs = 0, []
    for (before, n, row_blocks), qr, k, v in zip(rows, qs, ks, vs, strict=True):
        pairs.append((out[start:start + n].float(), _blocks_reference(qr, k, v, before, row_blocks, window)))
        start += n
    return manager, q, pairs


@pytest.mark.parametrize("backend", ["auto", "fa2"])
def test_image_blocks_on_the_sliding_layers_match_transformers_mask(backend):
    """The attention manager plans a step's blocks (`AttentionStep.blocks`) as a second pass and runs
    both: a fresh prompt with two images, one longer than the window; a row over kept keys whose block
    starts past a window of whole pages, which the block pass leaves out; and a row without images."""
    pytest.importorskip("flashinfer")
    rows = [(0, 300, ((5, 105), (150, 180))), (200, 120, ((10, 90),)), (0, 50, ())]
    manager, q, pairs = _attend_with_blocks(backend, rows, window=64, page=PAGE, q_heads=NQ, kv_heads=NKV)
    for got, want in pairs:
        torch.testing.assert_close(got, want, rtol=0, atol=ATOL)
    # each row's last query is the rows' plan's
    hidden = torch.arange(q.shape[0], device=DEVICE, dtype=torch.float32)[:, None]
    assert manager.select_last_hidden(hidden).flatten().tolist() == [299, 419, 469]


@pytest.mark.parametrize("backend", ["auto", "fa2"])
def test_an_image_past_the_window_on_gemmas_shape(backend):
    """The 26B's sliding geometry (16 query heads over 8 KV heads of 256, a 1024 window, 128-token pages)
    with a 280-token image after 1,100 tokens of text. A block's row holds more keys than fa2's scheduler
    sizes a windowed tile for (the window and the tile), so a split of its keys would drop the image's later
    tokens; the block pass plans unsplit."""
    pytest.importorskip("flashinfer")
    rows = [(0, 1400, ((1101, 1381),)), (0, 300, ((10, 290),))]
    _, _, pairs = _attend_with_blocks(backend, rows, window=1024, page=128, q_heads=16, kv_heads=8)
    for got, want in pairs:
        torch.testing.assert_close(got, want, rtol=0, atol=ATOL)


@pytest.mark.parametrize("tokens", [1, 16, 300])
def test_fused_experts_match_the_reference_loop(tokens):
    pytest.importorskip("triton")
    from mstar.model.gemma4.components.language_model import Gemma4Experts, _experts_loop

    torch.manual_seed(0)
    num_experts, hidden, inter, top_k = 16, 256, 128, 4
    experts = Gemma4Experts(num_experts=num_experts, hidden_size=hidden, intermediate_size=inter)
    experts = experts.to(device=DEVICE, dtype=torch.bfloat16)
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, hidden ** -0.5)
        experts.down_proj.normal_(0, inter ** -0.5)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=DEVICE)
    logits = torch.randn(tokens, num_experts, device=DEVICE)
    weights, selected = torch.softmax(logits, -1).topk(top_k, -1)
    weights = weights / weights.sum(-1, keepdim=True)  # fp32, as the router leaves them

    got = experts._dispatch(x, weights, selected, skip_invalid=False)
    want = _experts_loop(x, experts.gate_up_proj, experts.down_proj, weights, selected, num_experts)
    assert got.dtype == torch.bfloat16
    # the kernel accumulates in fp32 and scales before rounding, the loop rounds each expert first
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
