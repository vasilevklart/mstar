"""Which GPUs the GLM-5.2 kernels' paths apply to. The GPU checks go through
``current_platform``: an AMD GPU reports a CUDA-style capability (an MI300X is 9.4), which a raw
capability read takes for Hopper."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

def test_an_amd_gpu_gets_neither_pdl_nor_flashinfers_gemms(monkeypatch):
    from mstar.utils import dense_fp8, mla_prep

    rocm = SimpleNamespace(cuda_capability=lambda device=None: None,
                           has_cuda_capability=lambda major, minor=0, device=None: False)
    monkeypatch.setattr(dense_fp8, "current_platform", rocm)
    monkeypatch.setattr(mla_prep, "current_platform", rocm)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    device = torch.device("cuda", 0)
    monkeypatch.setattr(mla_prep, "_PDL", {})

    assert not mla_prep._pdl(device)
    assert not dense_fp8._probe_fi(device)
    for gemm in (dense_fp8._fi_cutlass, dense_fp8._fi_trtllm):
        assert not dense_fp8._probe_groupwise(device, gemm, ((256, 256),))


@pytest.mark.parametrize("capability, runs", [((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), False)])
def test_the_groupwise_gemms_are_probed_on_sm100_and_sm103_only(monkeypatch, capability, runs):
    from mstar.utils import dense_fp8

    monkeypatch.setattr(dense_fp8, "current_platform", SimpleNamespace(cuda_capability=lambda device=None: capability))
    launched = []

    def _fi_cutlass(x, w, s, glu):
        launched.append((w.shape, s.shape))

    assert dense_fp8._probe_groupwise(torch.device("cpu"), _fi_cutlass, ((256, 256), (1024, 256))) is runs
    assert launched == ([((256, 256), (2, 2)), ((1024, 256), (8, 2))] if runs else [])


def test_the_groupwise_gemms_take_only_what_no_other_implementation_does(monkeypatch):
    """The built-in rule on SM100: CUTLASS's GEMM above w8a16's token limit, on the shapes it takes. A
    table row whose GEMM didn't load falls to the rule."""
    from mstar.kernels import Choice
    from mstar.utils import dense_fp8

    device = torch.device("cuda", 0)
    monkeypatch.setitem(dense_fp8._FI_OK, device, False)
    monkeypatch.setitem(dense_fp8._W8A8_OK, device, False)
    monkeypatch.setitem(dense_fp8._FI_CUTLASS_OK, device, True)
    monkeypatch.setitem(dense_fp8._FI_TRTLLM_OK, device, False)

    def picks(n, k, glu, *tokens):
        return [dense_fp8._choose(device, n, k, glu, m)[0] for m in tokens]

    for rows in (None, ((64,), (Choice("flashinfer_trtllm"), Choice("flashinfer_cutlass")))):
        monkeypatch.setattr(dense_fp8, "_table_rows", lambda *shape, rows=rows: rows)
        assert picks(6144, 2048, False, 32, 33, 64, 65, 8192) == ["w8a16"] + ["flashinfer_cutlass"] * 4
    monkeypatch.setattr(dense_fp8, "_table_rows", lambda *shape: None)
    assert picks(256, 6144, True, 128, 129) == ["w8a16", "flashinfer_cutlass"]
    assert picks(2048, 2048 + 64, False, 4096) == picks(2044, 2048, False, 4096) == ["w8a16"]
    monkeypatch.setitem(dense_fp8._W8A8_OK, device, True)
    assert picks(6144, 2048, False, 33, 8192) == ["cublas", "cublas"]


# What dense_fp8 picked before its choice moved into the fp8_linear table: see the file's
# "made_by" for how it was recorded
GOLDEN = Path(__file__).with_name("fp8_linear_dispatch_942c1bcc8.json")


def _pick(dense_fp8, device, n, k, glu, m):
    """``_choose``'s pick in the golden file's encoding: the w8a16 tile it launches, as
    ``_w8a16`` resolves a row without a config."""
    impl, config = dense_fp8._choose(device, n, k, bool(glu), m)
    if impl != "w8a16":
        return impl
    tile = dict(config) if config else dense_fp8._w8a16_tiles(m, n, k, bool(glu))
    keys = ("DOT", "BN", "BK", "SPLIT", "STAGES", "num_warps", "TB")
    return "w8a16:" + "/".join(str(int(tile[key])) for key in keys if key in tile)


def test_each_gpu_picks_what_dense_fp8_picked_before_the_table(monkeypatch):
    """Every dense fp8 linear shape GLM-5.2 builds at TP8 and TP4 (and GLM-5.3's MLA and MLP
    shapes, should it turn dense_fp8 on), at every token boundary, on an H200 with and without
    flashinfer's and cuBLAS's GEMMs, an H200 NVL and an H100 (no table rows): the kernel and
    tile are the ones the dispatch before the fp8_linear table picked."""
    from mstar.kernels import DeviceKey, registry
    from mstar.utils import dense_fp8

    golden = json.loads(GOLDEN.read_text())
    monkeypatch.delenv("MSTAR_KERNEL_TABLES", raising=False)
    device = torch.device("cuda", 0)
    wrong = []
    for scen, (gpu, fi_ok, cublas_ok) in golden["scenarios"].items():
        monkeypatch.setattr(registry, "device_key", lambda dev, gpu=gpu: DeviceKey(gpu, "sm_90"))
        monkeypatch.setitem(dense_fp8._FI_OK, device, fi_ok)
        monkeypatch.setitem(dense_fp8._W8A8_OK, device, cublas_ok)
        # refused on SM90; tests before this one may have probed a real SM100
        monkeypatch.setitem(dense_fp8._FI_CUTLASS_OK, device, False)
        monkeypatch.setitem(dense_fp8._FI_TRTLLM_OK, device, False)
        registry.reset_lookups()
        for name, (n, k, glu) in golden["shapes"].items():
            want = [pick for count, pick in golden["picks"][scen][name] for _ in range(count)]
            got = [_pick(dense_fp8, device, n, k, glu, m) for m in golden["tokens"]]
            wrong += [(scen, name, m, w, g) for m, w, g in zip(golden["tokens"], want, got, strict=True) if w != g]
    registry.reset_lookups()
    assert not wrong, wrong[:10]


def test_an_unusable_cublas_block_gemm_falls_back(monkeypatch):
    """torch 2.10-2.12 have the blockwise scaled_mm API, but it raises off SM90 or on a cuBLASLt
    before 12.9 (the cu128 builds): the probe says so, and the large batches take w8a16."""
    from mstar.utils import dense_fp8

    def raises(*args, **kwargs):
        raise NotImplementedError("blockwise scaling needs cuBLASLt >= 12.9")

    monkeypatch.setattr(dense_fp8, "_W8A8_API", True)
    monkeypatch.setattr(dense_fp8, "_w8a8", raises)
    assert dense_fp8._probe_w8a8(torch.device("cpu")) is False
    taken = []
    monkeypatch.setattr(dense_fp8, "_w8a16", lambda *args: taken.append(1) or None)
    monkeypatch.setattr(dense_fp8, "_W8A8_OK", {torch.device("cpu"): False})
    dense_fp8._linear(torch.zeros(600, 256, dtype=torch.bfloat16),
                      torch.zeros(256, 256, dtype=torch.uint8), torch.ones(2, 2), (128, 128), False)
    assert taken == [1]
