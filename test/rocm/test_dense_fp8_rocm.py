"""GLM-5.2's dense fp8 linears on an AMD GPU: ``Fp8Linear`` keeps the checkpoint's values in the
format the GPU multiplies (FNUZ on a gfx942, rewritten at load), and every row of the GPU's
``fp8_linear`` table, at each GLM-5.2 shape it holds (TP1 and TP8 ranks) and both ends of the
row's token range, sits within fp8 tolerance of the reference (relative L2, as the fp8 MoE's
test) and replays its eager bits from a captured graph.

    pytest test/rocm/test_dense_fp8_rocm.py
"""
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mstar.kernels import device_key
from mstar.model.components.fp8_linear import Fp8ParallelGatedMLP
from mstar.platforms import current_platform
from mstar.utils import dense_fp8
from mstar.utils.fp8_block import dequantize_fp8_block_weight, e4m3fn_to_e4m3fnuz_

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or current_platform.fp8_dtype() is None,
    reason="dense fp8 on an AMD GPU with fp8 dots (gfx942 / gfx950)",
)

BLOCK = (128, 128)
TABLE = Path(dense_fp8.__file__).parents[1] / "kernels" / "tables" / "fp8_linear" / "gfx942.json"


def _native():
    return current_platform.fp8_dtype(torch.device("cuda", torch.cuda.current_device()))


def _checkpoint(rows, cols, gen):
    """An e4m3fn checkpoint tensor and its block scales, every byte value present (0x80, the
    e4m3fn -0 that is FNUZ's NaN, included)."""
    q = torch.randint(0, 256, (rows, cols), dtype=torch.uint8, device="cuda", generator=gen)
    q[(q & 0x7F) == 0x7F] = 0x80  # e4m3fn's NaNs out, -0 in
    s = torch.rand(-(-rows // BLOCK[0]), cols // BLOCK[1], device="cuda", generator=gen) * 1e-3 + 1e-4
    return q.view(torch.float8_e4m3fn), s


def test_the_gated_mlp_loads_in_the_gpus_format_and_keeps_every_value():
    """Loading an fp8 MLP's gate/up and down: after the load hook each linear holds the GPU's
    e4m3 format (FNUZ on a gfx942), the dequantized weight is the checkpoint's exactly, and a
    second hook changes nothing."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    mlp = Fp8ParallelGatedMLP(1024, 512, BLOCK).cuda()
    ckpt = {}
    for sid, name in enumerate(("gate", "up")):
        ckpt[name] = _checkpoint(512, 1024, gen)
        mlp.gate_up_proj.weight.weight_loader(mlp.gate_up_proj.weight, ckpt[name][0], sid)
        mlp.gate_up_proj.weight_scale_inv.weight_loader(mlp.gate_up_proj.weight_scale_inv, ckpt[name][1], sid)
    ckpt["down"] = _checkpoint(1024, 512, gen)
    mlp.down_proj.weight.weight_loader(mlp.down_proj.weight, ckpt["down"][0])
    mlp.down_proj.weight_scale_inv.weight_loader(mlp.down_proj.weight_scale_inv, ckpt["down"][1])
    want = {
        "gate_up": torch.cat([dequantize_fp8_block_weight(*ckpt[n], out_dtype=torch.float32) for n in ("gate", "up")]),
        "down": dequantize_fp8_block_weight(*ckpt["down"], out_dtype=torch.float32),
    }
    for _ in range(2):
        mlp.gate_up_proj.process_weights_after_loading("cuda")
        mlp.down_proj.process_weights_after_loading("cuda")
        for name in ("gate_up", "down"):
            lin = getattr(mlp, f"{name}_proj")
            assert lin.fp8_dtype == _native()
            got = dequantize_fp8_block_weight(lin.weight.view(lin.fp8_dtype), lin.weight_scale_inv,
                                              out_dtype=torch.float32)
            assert torch.equal(got, want[name]), name
    for tokens, tol in ((16, 0.01), (300, 0.06)):  # w8a16, then the Triton W8A8 (x quantized twice)
        x = torch.randn(tokens, 1024, device="cuda", generator=gen).bfloat16()
        h = (x.float() @ want["gate_up"].T)
        h = (F.silu(h[:, :512]) * h[:, 512:]).bfloat16().float()
        ref = h @ want["down"].T
        got = mlp(x).float()
        assert float((got - ref).norm() / ref.norm()) < tol, tokens


def _table_cases():
    if not TABLE.is_file():
        return []
    cases = []
    for entry in json.loads(TABLE.read_text())["entries"]:
        shape = entry["shape"]
        low = 1
        for key in entry["rows"]:
            high = 4096 if key == "*" else int(key)
            for m in sorted({low, high}):
                cases.append(pytest.param(shape["N"], shape["K"], bool(shape["glu"]), m,
                                          id=f"N{shape['N']}-K{shape['K']}-glu{shape['glu']}-M{m}"))
            low = high + 1
    return cases


def test_a_gfx942_reads_its_table():
    """An MI300X / MI325X finds the gfx942 rows for FNUZ weights (the table its dispatch reads)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    if current_platform.arch(dev) != "gfx942":
        pytest.skip("the table is gfx942's")
    entry = dense_fp8.FP8_LINEAR.lookup(torch.float8_e4m3fnuz, {"N": 6144, "K": 2048, "glu": 0}, dev)
    assert entry is not None and entry.source.endswith("gfx942.json"), device_key(dev)


@pytest.mark.parametrize("n, k, glu, m", _table_cases())
def test_every_table_row_is_within_fp8_tolerance_and_replays(n, k, glu, m):
    """Each row's kernel and tile at both ends of its token range on FNUZ weights: relative L2
    under 4 % (w8a16 rows under 0.5 %: bf16 x, exact products) against x times the dequantized
    weight in fp32, the largest error under 5 % of the largest output; a captured graph replays
    the eager bits."""
    dev = torch.device("cuda", torch.cuda.current_device())
    if current_platform.arch(dev) != "gfx942":
        pytest.skip("the table is gfx942's")
    fnuz = torch.float8_e4m3fnuz
    gen = torch.Generator(device="cuda").manual_seed(m)
    q, s = _checkpoint(2 * n if glu else n, k, gen)
    wref = dequantize_fp8_block_weight(q, s, out_dtype=torch.float32)
    q = q.view(torch.uint8).clone()
    s = s.clone()
    e4m3fn_to_e4m3fnuz_(q, s)
    x = torch.randn(m, k, device="cuda", generator=gen)
    x[:, torch.randint(0, k, (k // 512,), device="cuda", generator=gen)] *= 20
    x = x.bfloat16()
    h = x.float() @ wref.T
    ref = F.silu(h[:, :n]) * h[:, n:] if glu else h
    impl, _ = dense_fp8._choose(dev, n, k, glu, m, fp8_dtype=fnuz)
    eager = dense_fp8.linear(x, q, s, BLOCK, glu, fnuz)
    err = (eager.float() - ref)
    assert float(err.norm() / ref.norm()) < (0.005 if impl == "w8a16" else 0.04), impl
    assert float(err.abs().max() / ref.abs().max()) < 0.05, impl

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dense_fp8.linear(x, q, s, BLOCK, glu, fnuz)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = dense_fp8.linear(x, q, s, BLOCK, glu, fnuz)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager), impl
