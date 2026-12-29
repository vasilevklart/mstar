"""The ``dense_fp8`` kernels at one GLM-5.2 TP8 rank's shapes: each path (w8a16 FMA and dot,
flashinfer's and cuBLAS's W8A8 GEMMs) against a float64 oracle under a rounding bound, graph replay
and torch.compile."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mstar.utils.fp8_block import dequantize_fp8_block_weight  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="dense_fp8 kernels need CUDA")

BLOCK = (128, 128)
# (weight rows, K, glu) at one TP8 rank: fused q_a+kv_a (replicated), q_b (8 heads x 256),
# o_proj (K = 8 heads x 256), shared expert gate+up / down, dense-layer gate+up / down
SHAPES = {
    "qkv_a": (2624, 6144, False), "q_b": (2048, 2048, False), "o_proj": (6144, 2048, False),
    "shared_gu": (512, 6144, True), "shared_down": (6144, 256, False),
    "dense_gu": (3072, 6144, True), "dense_down": (6144, 1536, False),
}


# each W8A8 GEMM by the fp8_linear implementation that runs it
W8A8 = ("flashinfer", "cublas", "flashinfer_cutlass", "flashinfer_trtllm")
GROUPWISE = ("flashinfer_cutlass", "flashinfer_trtllm")


def _random_fp8(rows, cols, gen, block=BLOCK):
    """N(0, 0.02) times a log-uniform 1/4..4 factor per block (scales vary as a
    checkpoint's do), quantized per block; a ragged last row block keeps its own amax."""
    bo, bi = block
    nb = -(-rows // bo)
    w = torch.randn(nb * bo, cols, device="cuda", generator=gen) * 0.02
    f = torch.exp2(torch.rand(nb, 1, cols // bi, 1, device="cuda", generator=gen) * 4 - 2)
    w = (w.view(nb, bo, cols // bi, bi) * f)
    w[-1, rows - (nb - 1) * bo:] = 0.0
    s = w.abs().amax(dim=(1, 3)) / 448.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = (w / s[:, None, :, None]).to(torch.float8_e4m3fn).view(nb * bo, cols)[:rows]
    return q.contiguous().view(torch.uint8), s.contiguous()


def _x(tokens, cols, gen):
    """Normed-hidden-like rows: N(0, 1) with a few 20x outlier channels."""
    x = torch.randn(tokens, cols, device="cuda", generator=gen)
    x[:, torch.randint(0, cols, (max(1, cols // 512),), device="cuda", generator=gen)] *= 20
    return x.bfloat16()


def _oracle(x, q, s, glu):
    """float64 output; per element sum |x_k w_k| (the w8a16 accumulation term); sum
    |w_k| delta_k with delta_k the e4m3 rounding bound of x_k under its 128-group scale (the
    W8A8 activation term); and under glu, what bf16 rounding of the gate and up outputs
    moves silu(g) * u by (the W8A8 path rounds them before its SwiGLU). Under glu the first
    two propagate through silu(g) * u."""
    xd = x.double()
    wd = dequantize_fp8_block_weight(q, s, block_size=BLOCK, out_dtype=torch.float32).double()
    g = xd.abs().view(x.shape[0], -1, 128).amax(-1, keepdim=True) / 448.0
    delta = torch.maximum(xd.abs().view(x.shape[0], -1, 128) * 2.0**-4, g * 2.0**-9)
    y, mag, amag = xd @ wd.T, xd.abs() @ wd.abs().T, delta.view_as(xd) @ wd.abs().T
    imag = torch.zeros_like(y)
    if glu:
        n = y.shape[1] // 2
        gate, up = y[:, :n], y[:, n:]
        act = gate * torch.sigmoid(gate)
        # |d(silu(g) u)| <= 1.1 |u| dg + |silu(g)| du   (|silu'| <= 1.1)
        mag = 1.1 * up.abs() * mag[:, :n] + act.abs() * mag[:, n:]
        amag = 1.1 * up.abs() * amag[:, :n] + act.abs() * amag[:, n:]
        imag = 1.1 * up.abs() * gate.abs() + act.abs() * up.abs()
        y = act * up
    return y, mag, amag, imag


def _bf16_copies(x, q, s, glu):
    """The bf16 copies' numerics: the weight dequantized at load, a bf16 linear."""
    y = F.linear(x, dequantize_fp8_block_weight(q, s, block_size=BLOCK))
    if glu:
        g, u = y.chunk(2, dim=-1)
        y = F.silu(g) * u
    return y


def _worst(got, ref, bound):
    return float(((got.double() - ref).abs() / bound).max())


@pytest.fixture(scope="module")
def dense_fp8():
    from mstar.utils import dense_fp8

    dense_fp8.reserve("cuda")
    return dense_fp8


def _need(dense_fp8, impl):
    device = torch.device("cuda", torch.cuda.current_device())
    if not dense_fp8._runs(impl, device):
        pytest.skip(f"{impl}'s block-scaled fp8 GEMM is not available")


@pytest.fixture(scope="module")
def rank_weights(dense_fp8):
    gen = torch.Generator(device="cuda").manual_seed(0)
    return {name: _random_fp8(n, k, gen) for name, (n, k, _) in SHAPES.items()}


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 8, 16, 32, 64, 100])
def test_w8a16_within_the_rounding_bound(dense_fp8, rank_weights, name, tokens):
    """w8a16: exact products, fp32 accumulation over K terms, one bf16 rounding of the
    output (2^-8 |ref|); the bf16 copies add a 2^-8 weight rounding, so fp8 must also beat
    them in rms."""
    q, s = rank_weights[name]
    n, k, glu = SHAPES[name]
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = _x(tokens, k, gen)
    got = dense_fp8._w8a16(x, q, s, BLOCK, glu)
    ref, mag, _, _ = _oracle(x, q, s, glu)
    assert got.dtype == torch.bfloat16 and got.shape == ref.shape
    assert _worst(got, ref, 2.0**-8 * ref.abs() + k * 2.0**-24 * mag + 1e-30) <= 1.0
    bf16 = _bf16_copies(x, q, s, glu)
    rms = [float((y.double() - ref).pow(2).mean().sqrt()) for y in (got, bf16)]
    assert rms[0] <= rms[1], f"fp8 rms err {rms[0]:.3e} vs bf16 copies {rms[1]:.3e}"


@pytest.mark.parametrize("name", ["q_b", "dense_gu"])
@pytest.mark.parametrize("tokens", [1, 4, 8, 64])
def test_w8a16_reads_an_e4m3_weight_as_its_uint8_view(dense_fp8, rank_weights, name, tokens):
    """The kernel's masked loads fill 0, which doesn't cast to e4m3. The block FP8 format holds its weight in e4m3."""
    q, s = rank_weights[name]
    _, k, glu = SHAPES[name]
    x = _x(tokens, k, torch.Generator(device="cuda").manual_seed(tokens))
    assert torch.equal(dense_fp8._w8a16(x, q.view(torch.float8_e4m3fn), s, BLOCK, glu),
                       dense_fp8._w8a16(x, q, s, BLOCK, glu))


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("impl", W8A8)
@pytest.mark.parametrize("tokens", [3, 8, 33, 65, 300, 1025, 2048])
def test_w8a8_within_the_rounding_bound(dense_fp8, rank_weights, name, impl, tokens):
    """W8A8: x rounded to e4m3 under its 128-group scale (2^-4 relative, or 2^-9 of the
    scale for subnormals, allowing a power-of-two rounded scale), then exact products; the
    fp8 MMA's partial sums get 2^-11 of sum |x w|; under glu the gate and up outputs round
    to bf16 before the SwiGLU."""
    _need(dense_fp8, impl)
    q, s = rank_weights[name]
    n, k, glu = SHAPES[name]
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = _x(tokens, k, gen)
    got = dense_fp8._launch(impl, None, x, q, s, BLOCK, glu)
    ref, mag, amag, imag = _oracle(x, q, s, glu)
    bound = 2.0**-8 * (ref.abs() + imag) + 1.07 * amag + 2.0**-11 * mag + 1e-30
    assert got.shape == ref.shape and _worst(got, ref, bound) <= 1.0


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("impl", GROUPWISE)
def test_groupwise_gemms_multiply_the_quantized_x(dense_fp8, rank_weights, name, impl):
    """Given x as quantized, the GEMM's fp8 products are exact and accumulate in fp32: every token
    count to 48 (flashinfer's CUTLASS kernel for 17 to 32 tokens returns wrong rows), and counts
    around its 128-token tiles."""
    from mstar.utils.fused_moe.prefill import _group_quant

    _need(dense_fp8, impl)
    q, s = rank_weights[name]
    n, k, glu = SHAPES[name]
    # reused as the padding rows' memory: e4m3 NaNs
    torch.full((64 << 20,), 0xFF, dtype=torch.uint8, device="cuda")
    x = _x(300, k, torch.Generator(device="cuda").manual_seed(3))
    a, a_scale = _group_quant(x, 128)
    xq = a.double() * a_scale.double().repeat_interleave(128, 1)
    ref, mag, _, imag = _oracle(xq, q, s, glu)
    bound = 2.0**-8 * (ref.abs() + imag) + k * 2.0**-24 * mag + 1e-30
    wrong = [m for m in (*range(1, 49), 127, 128, 129, 255, 257, 300)
             if not _worst(dense_fp8._launch(impl, None, x[:m], q, s, BLOCK, glu), ref[:m], bound[:m]) <= 1.0]
    assert not wrong


@pytest.mark.parametrize("impl", ("w8a16", *W8A8))
@pytest.mark.parametrize("name", ["q_b", "shared_gu"])
def test_strided_and_unaligned_x_give_the_aligned_result(dense_fp8, rank_weights, monkeypatch, name, impl):
    _need(dense_fp8, impl)
    q, s = rank_weights[name]
    n, k, glu = SHAPES[name]
    x = _x(37, k, torch.Generator(device="cuda").manual_seed(4))
    strided = torch.zeros(37, 2 * k, dtype=x.dtype, device="cuda")
    strided[:, ::2] = x
    unaligned = torch.zeros(37 * k + 1, dtype=x.dtype, device="cuda")[1:].view(37, k)
    unaligned.copy_(x)
    monkeypatch.setattr(dense_fp8, "_choose", lambda *args: (impl, None))
    want = dense_fp8.linear(x, q, s, BLOCK, glu)
    assert torch.equal(dense_fp8.linear(strided[:, ::2], q, s, BLOCK, glu), want)
    assert torch.equal(dense_fp8.linear(unaligned, q, s, BLOCK, glu), want)


@pytest.mark.parametrize("impl", GROUPWISE)
@pytest.mark.parametrize("name", ["qkv_a", "shared_gu", "shared_down"])
@pytest.mark.parametrize("tokens", [3, 22, 130, 1025])
def test_groupwise_replay_follows_its_inputs(dense_fp8, rank_weights, name, impl, tokens):
    _need(dense_fp8, impl)
    q, s = rank_weights[name]
    q, s, glu = q.clone(), s.clone(), SHAPES[name][2]
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x = _x(tokens, q.shape[1], gen)

    def run():
        return dense_fp8._launch(impl, None, x, q, s, BLOCK, glu)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for _ in range(3):
        x.copy_(_x(tokens, q.shape[1], gen))
        s.mul_(1.25)
        q.copy_(q.roll(1, 0))
        graph.replay()
        assert torch.equal(out, run())


CAPTURE_AFTER_RESERVE = """
import sys
import torch
from mstar.utils import dense_fp8
from mstar.utils.fused_moe.prefill import _group_quant

impl = sys.argv[1]
dense_fp8.reserve("cuda")
if not dense_fp8._runs(impl, torch.device("cuda", 0)):
    sys.exit(77)
torch.manual_seed(0)
for n, k in ((2624, 6144), (6144, 2048), (6144, 256), (8192, 256)):
    q = torch.randint(0, 0x70, (n, k), dtype=torch.uint8, device="cuda")
    s = torch.rand(-(-n // 128), k // 128, device="cuda") * 1e-3
    x = torch.randn(40, k, device="cuda").bfloat16()
    for rows, group_major in ((None, True), (40, False)):  # Triton's kernels compile at their first launch
        _group_quant(x, 128, rows=rows, group_major=group_major)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        out = dense_fp8._launch(impl, None, x, q, s, (128, 128), False)
    x.normal_()
    graph.replay()
    assert torch.equal(out, dense_fp8._launch(impl, None, x, q, s, (128, 128), False)), (n, k)
"""


@pytest.mark.parametrize("impl", GROUPWISE)
def test_reserve_loads_every_groupwise_kernel_a_capture_launches(impl):
    """In a new process, a GEMM's first launch after ``reserve`` is inside a capture."""
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", CAPTURE_AFTER_RESERVE, impl], cwd=root,
                          capture_output=True, text=True, timeout=600, check=False)
    if done.returncode == 77:
        pytest.skip(f"{impl}'s block-scaled fp8 GEMM is not available")
    assert done.returncode == 0, done.stderr[-3000:]


def test_graph_replay_is_bitwise_and_leaves_the_counters_at_zero(dense_fp8, rank_weights):
    """Split-K programs finish in any order; the last one sums the partials in split order,
    so every replay gives the same bits."""
    q, s = rank_weights["shared_gu"]
    gen = torch.Generator(device="cuda").manual_seed(1)
    x = _x(4, 6144, gen)
    cfg = dict(BN=16, BK=128, SPLIT=16, DOT=True, STAGES=3, num_warps=4)
    eager = dense_fp8._w8a16(x, q, s, BLOCK, True, cfg)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dense_fp8._w8a16(x, q, s, BLOCK, True, cfg)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = dense_fp8._w8a16(x, q, s, BLOCK, True, cfg)
    for _ in range(20):
        graph.replay()
        assert torch.equal(out, eager)
    torch.cuda.synchronize()
    assert int(dense_fp8._COUNTERS[x.device].abs().sum()) == 0


def test_op_compiles_whole(dense_fp8, rank_weights):
    """An opaque custom op: fullgraph compile succeeds and matches eager bit for bit."""
    q, s = rank_weights["o_proj"]
    x = _x(3, 2048, torch.Generator(device="cuda").manual_seed(2))

    def f(x):
        return dense_fp8.linear(x * 2.0, q, s, BLOCK) + 1.0

    torch._dynamo.reset()
    assert torch.equal(torch.compile(f, fullgraph=True)(x), f(x))

