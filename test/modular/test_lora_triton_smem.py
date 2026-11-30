"""The Triton LoRA backend sizes its launch configs by the shared memory Triton launches its
kernels against, also on ROCm, where torch's device properties have no
``shared_memory_per_block_optin``. Runs without a GPU: torch's and Triton's views of an
MI325X are stand-ins."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

triton = pytest.importorskip("triton")
if not hasattr(triton, "runtime"):  # this directory's conftest stand-in, where Triton isn't installed
    pytest.skip("needs Triton installed", allow_module_level=True)

import mstar.engine.resources.lora.triton_backend as tb  # noqa: E402

# an MI325X's (gfx942) shared memory, its LDS, per block: what HIP reports as sharedMemPerBlock
MI325X_LDS = 65536


@pytest.fixture
def mi325x(monkeypatch):
    """torch's device properties as a ROCm build has them (no opt-in limit), and Triton's
    HIP driver reporting the LDS. Returns the device indices Triton was asked about."""
    props = SimpleNamespace(
        name="AMD Instinct MI325X", gcnArchName="gfx942:sramecc+:xnack-",
        shared_memory_per_block=MI325X_LDS, multi_processor_count=304,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
    asked = []
    utils = SimpleNamespace(
        get_device_properties=lambda index: asked.append(index) or {"max_shared_mem": MI325X_LDS},
    )
    # what `triton.runtime.driver.set_active` sets; restored after the test
    monkeypatch.setattr(triton.runtime.driver, "_active", SimpleNamespace(utils=utils))
    tb._smem_limit.cache_clear()
    yield asked
    tb._smem_limit.cache_clear()


def test_the_limit_on_rocm_is_the_lds_triton_reports(mi325x):
    assert tb._smem_limit(3) == MI325X_LDS
    assert mi325x == [3]


# decode and prefill widths, a rank in one tile and a tiled one
@pytest.mark.parametrize("tokens,max_rank", [(32, 16), (32, 320), (2048, 64), (2048, 320)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_launch_configs_on_rocm_fit_its_lds(mi325x, tokens, max_rank, dtype):
    """The configs a capture sizes its LoRA steps with, on a device whose torch properties
    have no opt-in limit: each fits the 64 KB, and a prefill config an H200 holds falls back
    to fewer stages or smaller tiles."""
    cfg = tb._tiles(tokens, max_rank, dtype, torch.device("cuda", 0))
    block_r = tb._rank_tiles(max_rank)[0]
    assert tb._shrink_smem(cfg.shrink, block_r, dtype.itemsize) <= MI325X_LDS
    assert tb._expand_smem(cfg.expand, block_r, dtype.itemsize) <= MI325X_LDS
    if tokens >= tb._PREFILL_TOKENS:
        assert cfg.shrink != tb._PREFILL_SHRINK[0]
