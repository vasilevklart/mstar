"""Which GPUs the GLM-5.2 kernels' paths apply to. The GPU checks go through
``current_platform``: an AMD GPU reports a CUDA-style capability (an MI300X is 9.4), which a raw
capability read takes for Hopper."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

def test_an_amd_gpu_gets_neither_pdl_nor_the_sm90_gemm(monkeypatch):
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


FNUZ = torch.float8_e4m3fnuz


def _gpu_multiplying(monkeypatch, dense_fp8, fmt):
    """dense_fp8 on a GPU whose fp8 dots take ``fmt`` (a gfx942: FNUZ), with no table rows."""
    monkeypatch.setattr(dense_fp8, "current_platform", SimpleNamespace(
        fp8_dtype=lambda device=None: fmt, is_rocm=lambda: fmt == FNUZ))
    monkeypatch.setattr(dense_fp8, "_NATIVE", {})
    monkeypatch.setattr(dense_fp8, "_table_rows", lambda *args: None)


def test_fnuz_weights_take_w8a16_then_the_triton_w8a8(monkeypatch):
    """Weights a gfx942 loads as FNUZ, without a table row: w8a16 up to the built-in token
    limit, the Triton W8A8 kernel above it. flashinfer's and cuBLAS's GEMMs read e4m3fn only,
    so they never take FNUZ bytes even where they run; e4m3fn bytes keep the rule they had."""
    from mstar.utils import dense_fp8

    _gpu_multiplying(monkeypatch, dense_fp8, FNUZ)
    device = torch.device("cuda", 0)
    monkeypatch.setitem(dense_fp8._FI_OK, device, True)
    monkeypatch.setitem(dense_fp8._W8A8_OK, device, True)
    picks = {m: dense_fp8._choose(device, 2048, 2048, False, m, fp8_dtype=FNUZ)[0]
             for m in (1, 32, 33, 512, 4096)}
    w8a8 = "triton_w8a8"
    assert picks == {1: "w8a16", 32: "w8a16", 33: w8a8, 512: w8a8, 4096: w8a8}
    assert dense_fp8._choose(device, 256, 6144, True, 128, fp8_dtype=FNUZ)[0] == "w8a16"
    assert dense_fp8._choose(device, 2048, 2048, False, 33)[0] == "flashinfer"
    assert dense_fp8._choose(device, 2048, 2048, False, 513)[0] == "cublas"


def test_a_row_runs_only_where_its_gemm_reads_the_weights(monkeypatch):
    """A table row naming flashinfer or cuBLAS falls back to the built-in rule on FNUZ bytes; a
    W8A8 row on a GPU that multiplies another format than the weights' does too (w8a16)."""
    from mstar.kernels.table import Choice
    from mstar.utils import dense_fp8

    device = torch.device("cuda", 0)
    w8a8 = "triton_w8a8"
    rows = ((16, 512, 2048), (Choice("w8a16", {"DOT": False}), Choice("cublas"), Choice("flashinfer"),
                              Choice(w8a8, {"BM": 64})))
    for native, m, want in ((FNUZ, 8, ("w8a16", {"DOT": False})), (FNUZ, 100, (w8a8, None)),
                            (FNUZ, 1000, (w8a8, None)), (FNUZ, 4096, (w8a8, {"BM": 64})),
                            (torch.float8_e4m3fn, 4096, ("w8a16", None))):
        _gpu_multiplying(monkeypatch, dense_fp8, native)
        monkeypatch.setattr(dense_fp8, "_table_rows", lambda *args: rows)
        monkeypatch.setitem(dense_fp8._FI_OK, device, True)
        monkeypatch.setitem(dense_fp8._W8A8_OK, device, True)
        assert dense_fp8._choose(device, 2048, 2048, False, m, fp8_dtype=FNUZ) == want, (native, m)


GLM52_DENSE = {  # (N, K, glu) of GLM-5.2's fp8 linears under kernels: auto, at TP1 and TP8
    "qkv_a": (2624, 6144, 0), "q_b_tp1": (16384, 2048, 0), "o_proj_tp1": (6144, 16384, 0),
    "dense_gu_tp1": (12288, 6144, 1), "dense_down_tp1": (6144, 12288, 0), "q_b_tp8": (2048, 2048, 0),
    "o_proj_tp8": (6144, 2048, 0), "dense_gu_tp8": (1536, 6144, 1), "dense_down_tp8": (6144, 1536, 0),
}


@pytest.mark.parametrize("gpu", ["AMD Instinct MI300X", "AMD Instinct MI325X"])
def test_a_gfx942_reads_its_fp8_linear_rows(monkeypatch, gpu):
    """The gfx942 table holds every GLM-5.2 dense shape at TP1 and TP8 for FNUZ weights: each
    token count takes its row's kernel and tile; e4m3fn bytes find no row there."""
    from mstar.kernels import DeviceKey, registry
    from mstar.utils import dense_fp8

    monkeypatch.delenv("MSTAR_KERNEL_TABLES", raising=False)
    monkeypatch.setattr(registry, "device_key", lambda dev: DeviceKey(gpu, "gfx942"))
    monkeypatch.setattr(dense_fp8, "current_platform", SimpleNamespace(
        fp8_dtype=lambda device=None: FNUZ, is_rocm=lambda: True))
    registry.reset_lookups()
    device = torch.device("cuda", 0)
    try:
        for name, (n, k, glu) in GLM52_DENSE.items():
            entry = dense_fp8.FP8_LINEAR.lookup(FNUZ, {"N": n, "K": k, "glu": glu}, device)
            assert entry is not None, name
            assert entry.source.endswith("fp8_linear/gfx942.json")
            low = 1
            for key, choice in entry.rows:
                for m in {low, key or 8192}:
                    assert dense_fp8._choose(device, n, k, bool(glu), m, fp8_dtype=FNUZ) == (
                        choice.impl, choice.config), (name, m)
                low = (key or 0) + 1
            assert dense_fp8._table_rows(device, n, k, bool(glu)) is None
    finally:
        registry.reset_lookups()


@pytest.mark.parametrize("impl, config, key", [
    ("triton_w8a8", {"BM": 64, "BN": 128, "STAGES": 2, "num_warps": 4}, 512),  # no GROUP_M
    ("triton_w8a8", {"BM": 64, "BN": 128, "GROUP_M": 8, "STAGES": 2, "num_warps": 4, "SPLIT": 2}, 512),
    ("w8a16", {"DOT": False, "BN": 8, "BK": 512, "SPLIT": 1, "STAGES": 2, "num_warps": 2}, 8),  # FMA > 4
    ("w8a16", {"DOT": False, "BN": 8, "BK": 512, "SPLIT": 1, "STAGES": 2, "num_warps": 2, "TB": 16}, 2),
    ("w8a16", {"BN": 64, "BK": 128, "SPLIT": 1, "STAGES": 2}, 64),  # no num_warps
])
def test_a_tile_its_kernel_would_refuse_fails_at_lookup(monkeypatch, impl, config, key):
    """A hand-written table row the kernels can't launch is refused when the shape is looked
    up, not at the first batch of that size."""
    from mstar.kernels.table import Choice
    from mstar.utils import dense_fp8

    good = Choice("triton_w8a8", {"BM": 128, "BN": 128, "GROUP_M": 8, "STAGES": 2, "num_warps": 8,
                                  "waves_per_eu": 2})
    device = torch.device("cuda", 0)
    for row, ok in ((good, True), (Choice(impl, config), False)):
        entry = SimpleNamespace(rows=((key, row), (None, good)), source="t.json")
        monkeypatch.setattr(dense_fp8, "FP8_LINEAR", SimpleNamespace(lookup=lambda *a, e=entry: e))
        monkeypatch.setattr(dense_fp8, "_ROWS", {})
        if ok:
            assert dense_fp8._table_rows(device, 2048, 2048, False, FNUZ) == ((key,), (row, good))
        else:
            with pytest.raises(ValueError, match="would refuse"):
                dense_fp8._table_rows(device, 2048, 2048, False, FNUZ)
