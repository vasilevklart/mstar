"""gpt-oss's kernels on a GPU: the sinks' Triton scale, and both MXFP4 expert layouts against the same math in torch.
Skipped without CUDA; the FlashInfer case needs a Hopper GPU (its first run compiles FlashInfer's MoE module)."""

import pytest
import torch

from mstar.engine.resources.attn.sinks import apply_sinks_
from mstar.model.components.mxfp4_moe import BF16, FLASHINFER_SM90
from mstar.model.gpt_oss.tests.test_gpt_oss import _random_experts
from mstar.utils.fused_moe import mxfp4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
# the largest step, as gpt-oss's 2048-token budget
_MAX_TOKENS = 2048


def test_sinks_kernel_matches_torch():
    g = torch.Generator(device="cuda").manual_seed(0)
    out = torch.randn(37, 12, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    lse = torch.randn(37, 12, device="cuda", generator=g) * 4
    lse[3] = -torch.inf
    sinks = torch.randn(12, device="cuda", generator=g)
    want = (out.float() * torch.sigmoid(lse - sinks).unsqueeze(-1)).to(torch.bfloat16)
    torch.testing.assert_close(apply_sinks_(out.clone(), lse, sinks), want, rtol=0, atol=1e-2)


@pytest.mark.parametrize("experts", [32, 128])
def test_router_kernel_matches_torch(experts):
    # the CUDA router (one Triton program a token) on bf16 logits, as served, where ties are common: each token's
    # experts are a top k of its logits (where logits tie, either expert is one), and each weight is the softmax of
    # the chosen logits at its own slot
    from mstar.model.gpt_oss.config import GptOssConfig
    from mstar.model.gpt_oss.language_model import GptOssRouter
    from mstar.model.gpt_oss.tests.test_gpt_oss import _config

    config = GptOssConfig.from_dict(_config(num_local_experts=experts, num_experts_per_tok=4))
    router = GptOssRouter(config).to(device="cuda", dtype=torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        # logits of order one, as a trained router's: with large ones the k-th expert's softmax can underflow to 0
        # and tie, where the kernel picks the lower id and torch.topk the larger logit
        router.weight.normal_(0.0, 0.02, generator=g)
        router.bias.normal_(generator=g)
    x = torch.randn(300, router.weight.shape[1], device="cuda", generator=g).to(torch.bfloat16)
    logits = torch.nn.functional.linear(x, router.weight, router.bias)
    top, _ = torch.topk(logits, 4, dim=-1)
    got_w, got_ids = router(x)
    assert (got_w.dtype, got_ids.dtype) == (torch.float32, torch.int64)
    assert all(len(set(row)) == 4 for row in got_ids.tolist())
    chosen = logits.gather(-1, got_ids)
    torch.testing.assert_close(chosen.sort(dim=-1, descending=True).values, top, rtol=0, atol=0)
    torch.testing.assert_close(got_w, torch.softmax(chosen.float(), dim=-1), rtol=1e-5, atol=1e-6)


def _reference(experts_cpu, x, weights, ids):
    """The bf16 layout's torch math, on the experts before they're finalized for the GPU."""
    ref = experts_cpu
    ref.finalize(BF16)
    return ref._reference(x.cpu().float(), weights.cpu(), ids.cpu()).cuda()


def _routing(tokens, experts, top_k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(tokens, experts, device="cuda", generator=g)
    top, ids = logits.topk(top_k, dim=-1)
    return torch.softmax(top, dim=-1), ids


@pytest.mark.parametrize("tokens", [1, 7, 300])
def test_bf16_experts_match_torch(tokens):
    E, H, I, k = 8, 256, 384, 4
    x = torch.randn(tokens, H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)) * 0.5
    weights, ids = _routing(tokens, E, k, 2)
    want = _reference(_random_experts(E, H, I).float(), x, weights, ids)
    experts = _random_experts(E, H, I).to(device="cuda", dtype=torch.bfloat16)
    assert experts.finalize(BF16) == BF16
    # the engine casts the node to its dtype after the model finalizes
    experts.to(torch.bfloat16)
    got = experts(x.to(torch.bfloat16), weights, ids).float()
    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2 * want.abs().max().item())


_hopper = pytest.mark.skipif(
    not (torch.cuda.is_available() and mxfp4.flashinfer_sm90_applies(torch.device("cuda"))),
    reason="FlashInfer's SM90 MXFP4 MoE runs on Hopper",
)
# hidden and intermediate off the kernel's 128 tile, as gpt-oss's 2880 is, so the padding is exercised
_E, _H, _I, _K = 8, 320, 352, 4


def _tuned_buckets():
    """The token buckets FlashInfer's process-wide tuner holds a tactic for, for the MoE's first GEMM."""
    from flashinfer.autotuner import AutoTuner

    return {key.nearest_profile[0][0] for key in AutoTuner.get().profiling_cache
            if key.custom_op == "trtllm::fused_moe::gemm1"}


@pytest.fixture
def untuned(tmp_path, monkeypatch):
    """FlashInfer's tuner starts each case empty: its tactics are process-wide, so a case run after a tuned one
    would otherwise run the tuned tactics whatever the order or selection of cases. The tactics file goes to a
    compile cache directory of the case's own, so none is reused from an earlier run."""
    from flashinfer.autotuner import AutoTuner

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    AutoTuner.get().clear_cache()
    yield tmp_path
    AutoTuner.get().clear_cache()


def _check_flashinfer_experts(tokens, tactics):
    """FlashInfer's experts at ``tokens`` against torch, on its ``default`` tactics, ones ``tuned`` at load, or ones
    the load ``loaded`` from an earlier start's file."""
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket

    x = torch.randn(tokens, _H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)) * 0.5
    weights, ids = _routing(tokens, _E, _K, 2)
    want = _reference(_random_experts(_E, _H, _I).float(), x, weights, ids)
    experts = _random_experts(_E, _H, _I).to(device="cuda", dtype=torch.bfloat16)
    assert experts.finalize(FLASHINFER_SM90, max_tokens=_MAX_TOKENS) == FLASHINFER_SM90
    # the engine casts the node to its dtype after the model finalizes; FlashInfer's swiglu scalars stay fp32
    experts.to(torch.bfloat16)
    if tactics != "default":
        experts.autotune(_K, torch.bfloat16)
    if tactics == "tuned":
        # the bucket this step looks its tactic up in was tuned (the default tactic is correct too, so the numbers
        # alone wouldn't show a miss)
        assert map_to_hybrid_bucket(tokens, _MAX_TOKENS) in _tuned_buckets()
    else:
        # nothing profiled, for either GEMM: no tuning, or all of it loaded
        from flashinfer.autotuner import AutoTuner

        assert not AutoTuner.get().profiling_cache
    got = experts(x.to(torch.bfloat16), weights, ids).float()
    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2 * want.abs().max().item())


@_hopper
@pytest.mark.parametrize("tokens", [1, 16, 300])
def test_flashinfer_experts_match_torch(tokens, untuned):
    _check_flashinfer_experts(tokens, "default")


@_hopper
@pytest.mark.parametrize("tokens", [1, 48, 300, 600, 1500, _MAX_TOKENS, 3000])
def test_autotuned_flashinfer_experts_match_torch(tokens, untuned):
    # the tactics serving runs, tuned at load: steps between the powers of two (600, 1500) take the 256-step
    # buckets', and one past the largest step the largest bucket's
    _check_flashinfer_experts(tokens, "tuned")


@_hopper
def test_tuned_tactics_are_kept_for_the_next_start(untuned, monkeypatch):
    from flashinfer.autotuner import AutoTuner

    cuda = torch.device("cuda")
    path = mxfp4.tactics_cache_path(cuda, _MAX_TOKENS)
    assert path is not None and path.parent.parent == untuned
    # another bucket range is another file
    assert mxfp4.tactics_cache_path(cuda, 1024) != path
    _check_flashinfer_experts(600, "tuned")
    assert path.is_file()
    # the next start: an empty tuner, the same compile cache directory. Its tuning loads the file, profiles nothing
    AutoTuner.get().clear_cache()
    _check_flashinfer_experts(1500, "loaded")
    # a file that doesn't hold tactics is tuned over, and written whole again: the next start loads it
    for broken in ("{", "[]"):
        AutoTuner.get().clear_cache()
        path.write_text(broken)
        _check_flashinfer_experts(600, "tuned")
        AutoTuner.get().clear_cache()
        _check_flashinfer_experts(1500, "loaded")
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR")
    assert mxfp4.tactics_cache_path(cuda, _MAX_TOKENS) is None


@_hopper
def test_a_tactics_file_that_cant_be_saved_still_tunes(untuned, monkeypatch):
    from flashinfer.autotuner import AutoTuner

    def full_disk(self, path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(AutoTuner, "save_configs", full_disk)
    _check_flashinfer_experts(600, "tuned")
    assert not mxfp4.tactics_cache_path(torch.device("cuda"), _MAX_TOKENS).exists()
