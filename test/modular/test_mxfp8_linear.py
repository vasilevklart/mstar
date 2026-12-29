"""`Mxfp8Linear` against the dequantized fp32 product, in every shard mode, at the widths of GLM-5.4's linears on one TP
rank: a linear computes its rank's rows (COLUMN), its rank's partial sum (ROW) or both halves of a SwiGLU, on the CPU
within bf16's rounding and on a GPU with the block-scaled GEMM within that of the MXFP8 activation as well. The fused
q_a + kv_a, the scales' layout (a wrong one must fail the same bound), torch.compile and a replayed CUDA graph."""
import types

import pytest
import torch
import torch.nn.functional as F

from mstar.model.components.block_scaled import MXFP8
from mstar.model.components.fp8_linear import (
    COLUMN,
    REPLICATED,
    ROW,
    Fp8Linear,
    Mxfp8Linear,
    Mxfp8ParallelGatedMLP,
    dense_fp8_layers,
)
from mstar.model.components.mla import MLAAttention
from mstar.model.glm52.config import Glm52ModelConfig
from mstar.model.utils import process_weights_after_loading
from mstar.platforms import current_platform
from mstar.utils.fp8_block import (
    FP8_DTYPE,
    Fp8BlockQuantConfig,
    Mxfp8QuantConfig,
    dequant_fp8_block_stream,
    dequantize_fp8_block_weight,
    swizzle_block_scales,
)

GPU = torch.cuda.is_available() and current_platform.has_block_scaled_gemm()
needs_gemm = pytest.mark.skipif(not GPU, reason="needs a GPU with cuBLASLt's block-scaled GEMMs")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_gemm)]


class _Group:
    """Rank ``rank`` of ``world_size``, whose all-reduce keeps this rank's partial and records it."""

    def __init__(self, rank=0, world_size=2):
        self.rank, self.world_size, self.reduced = rank, world_size, []

    def all_reduce(self, x):
        self.reduced.append(x.clone())
        return x


def _checkpoint(rows, cols, seed=0, device="cpu"):
    """One linear as an MXFP8 checkpoint stores it: e4m3 ``[rows, cols]``, UE8M0 bytes ``[rows, cols // 32]``. Its
    blocks' magnitudes spread over 2^-4 .. 2^4, so a scale read for another block shows."""
    g = torch.Generator(device).manual_seed(seed)
    spread = torch.exp2(torch.rand(rows, cols // 32, 1, device=device, generator=g) * 8 - 4)
    blocks = torch.randn(rows, cols // 32, 32, device=device, generator=g) * 0.02 * spread
    exponent = torch.ceil(torch.log2(blocks.abs().amax(-1) / 448.0))
    weight = (blocks / torch.exp2(exponent)[..., None]).view(rows, cols).to(FP8_DTYPE)
    return weight, (exponent + 127).to(torch.uint8)


def _fp32(weight, scale):
    """What the pair stands for, from the format's definition: each value times ``2 ** (byte - 127)``."""
    return weight.float() * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)


def _x(rows, cols, seed=1, device="cpu"):
    g = torch.Generator(device).manual_seed(seed)
    return torch.randn(rows, cols, device=device, generator=g).bfloat16()


def _fill(linear, pair, shard_id=None):
    for name, tensor in zip(("weight", "weight_scale_inv"), pair, strict=True):
        param = getattr(linear, name)
        param.weight_loader(param, tensor, *(() if shard_id is None else (shard_id,)))


def _loaded(pair, device="cpu", **kwargs):
    rows, cols = pair[0].shape
    linear = Mxfp8Linear(cols, rows, **kwargs).to(device)
    _fill(linear, pair)
    linear.process_weights_after_loading(device)
    return linear


def _within_rounding(got, x, w):
    """Whether ``got`` is ``x @ w.T`` (``w`` this rank's, in fp32) within one bf16 rounding of the output and, on the
    CPU, of each weight; on the GPU of the fp8 MMA's partial sums over the activation as MXFP8 rounds it."""
    if x.is_cuda:
        xd = MXFP8.dequantize(MXFP8.quantize(x)).double()
        slack = 2.0**-11
    else:
        xd, slack = x.double(), 2.0**-8
    ref, magnitude = xd @ w.double().t(), xd.abs() @ w.double().abs().t()
    bound = 2.0**-8 * ref.abs() + slack * magnitude + 1e-30
    return bool(((got.double() - ref).abs() <= bound).all())


# one TP 8 rank of GLM-5.4: rows, columns, how it shards; TP 4's are the same with twice the sharded side
LINEARS = {
    "q_a": (2048, 6144, REPLICATED), "kv_a": (576, 6144, REPLICATED), "q_b": (2048, 2048, COLUMN),
    "o_proj": (6144, 2048, ROW), "dense_down": (6144, 1536, ROW), "shared_down": (6144, 256, ROW),
    "indexer_wk": (128, 6144, REPLICATED), "indexer_wq_b": (4096, 2048, REPLICATED),
}
MERGED = {"dense_gate_up": (3072, 6144), "shared_gate_up": (512, 6144)}


@pytest.mark.parametrize("tp", [8, 4])
def test_the_gemm_takes_glm54s_widths(tp):
    for rows, cols, shard in LINEARS.values():
        grow = 8 // tp
        MXFP8.check(rows * grow if shard == COLUMN else rows, cols * grow if shard == ROW else cols, torch.bfloat16)
    for rows, cols in MERGED.values():
        MXFP8.check(rows * 8 // tp, cols, torch.bfloat16)
    MXFP8.check(2048 + 576, 6144, torch.bfloat16)  # q_a and kv_a fused


# ---------------------------------------------------------------------------
# The format, its config and the load
# ---------------------------------------------------------------------------


def test_a_scale_byte_multiplies_the_weight():
    pair = _checkpoint(48, 96)
    want = _fp32(*pair)
    assert torch.equal(dequantize_fp8_block_weight(*pair, (1, 32), torch.float32), want)
    stream = iter([("a.weight", pair[0]), ("a.weight_scale_inv", pair[1])])
    ((name, got),) = dequant_fp8_block_stream(stream, Mxfp8QuantConfig(), torch.float32)
    assert name == "a.weight" and torch.equal(got, want)


# zai-org/GLM-5.4's, less most of its exclusions
GLM54 = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "mxfp8", "scale_fmt": "ue8m0",
         "weight_block_size": [1, 32], "modules_to_not_convert": ["lm_head"]}


def test_the_checkpoints_config():
    assert Mxfp8QuantConfig.from_hf_config_dict(GLM54) == Mxfp8QuantConfig(ignore=("lm_head",))
    assert Fp8BlockQuantConfig.from_hf_config_dict(GLM54) is None
    assert Mxfp8QuantConfig.from_hf_config_dict({"quant_method": "fp8", "weight_block_size": [128, 128]}) is None
    assert Mxfp8QuantConfig.from_hf_config_dict(None) is None
    for wrong in ({"weight_block_size": [128, 128]}, {"scale_fmt": "float"}, {"activation_scheme": "static"}):
        with pytest.raises(ValueError, match="mxfp8"):
            Mxfp8QuantConfig.from_hf_config_dict({**GLM54, **wrong})


def _config(quant, **kwargs):
    return types.SimpleNamespace(dense_fp8=True, hidden_act="silu", quantization_config=quant, **kwargs)


def test_a_configs_format_picks_its_linears():
    assert dense_fp8_layers(types.SimpleNamespace()) is None
    layers = dense_fp8_layers(_config(Mxfp8QuantConfig(), kernels="reference"))
    linear = layers.linear(64, 32)
    assert type(linear) is Mxfp8Linear and linear.reference
    assert type(layers.gated_mlp(64, 64)) is Mxfp8ParallelGatedMLP
    linear = dense_fp8_layers(_config(Fp8BlockQuantConfig((16, 16)))).linear(64, 32)
    assert type(linear) is Fp8Linear and linear.block_size == (16, 16) and not linear.reference
    with pytest.raises(ValueError, match="quantization_config"):
        dense_fp8_layers(_config(None))


def test_shards_keep_the_checkpoints_bytes():
    """Each rank's rows or columns, weight and scales alike, and no cast of the module touches them."""
    weight, scale = _checkpoint(96, 128)
    group = _Group(rank=1)
    column = Mxfp8Linear(128, 96, group, shard=COLUMN)
    row = Mxfp8Linear(128, 96, group, shard=ROW)
    merged = Mxfp8Linear(128, 192, group, shard=COLUMN, merged=2)
    up = _checkpoint(96, 128, seed=3)
    _fill(column, (weight, scale))
    _fill(row, (weight, scale.view(torch.float8_e8m0fnu)))
    _fill(merged, (weight, scale), 0)
    _fill(merged, up, 1)
    want = {column: (weight[48:], scale[48:]), row: (weight[:, 64:], scale[:, 2:]),
            merged: (torch.cat([weight[48:], up[0][48:]]), torch.cat([scale[48:], up[1][48:]]))}
    for linear, (data, scales) in want.items():
        linear.to(torch.bfloat16)
        assert linear.quantized_tensors() == {"weight": torch.uint8, "weight_scale_inv": torch.uint8}
        assert torch.equal(linear.weight, data.contiguous().view(torch.uint8))
        assert torch.equal(linear.weight_scale_inv, scales)
        assert linear.weight.weight_loader.func == linear._load  # reattached by the cast

    with pytest.raises(AssertionError, match="scale block"):
        Mxfp8Linear(96, 64, group, shard=ROW)  # 48 columns a rank
    with pytest.raises(TypeError, match="UE8M0"):
        column.weight_scale_inv.weight_loader(column.weight_scale_inv, scale.float())
    # widened, as a loader does to block fp8's fp32 scales, the parameter would take the bytes as numbers
    column.weight_scale_inv.data = column.weight_scale_inv.data.float()
    with pytest.raises(TypeError, match="UE8M0"):
        column.weight_scale_inv.weight_loader(column.weight_scale_inv, scale)


# ---------------------------------------------------------------------------
# The product
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(LINEARS))
def test_every_shard_mode_matches_fp32(name, device):
    rows, cols, shard = LINEARS[name]
    world = 1 if shard is REPLICATED else 2
    full = _checkpoint(rows * (world if shard == COLUMN else 1), cols * (world if shard == ROW else 1), device=device)
    w = _fp32(*full)
    x = _x(5, w.shape[1], device=device)
    for rank in range(world):
        group = _Group(rank, world)
        linear = _loaded(full, device, comm_group=group, shard=shard, reduce_results=shard == ROW)
        assert (linear.weight_scale is not None) == (device == "cuda")
        mine = (w[rank * rows:(rank + 1) * rows] if shard == COLUMN else w[:, rank * cols:(rank + 1) * cols])
        x_mine = x[:, rank * cols:(rank + 1) * cols] if shard == ROW else x
        got = linear(x_mine)
        assert got.dtype == torch.bfloat16 and got.shape == (5, rows)
        assert _within_rounding(got, x_mine.contiguous(), mine)
        assert len(group.reduced) == (1 if shard == ROW else 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(MERGED))
def test_the_merged_gate_up_and_the_gated_mlp(name, device):
    """Each rank's gate rows over its up rows, their SwiGLU, and the MLP's partials, which add up to the whole."""
    rows, hidden = MERGED[name]
    inter = rows  # over two ranks
    pairs = [_checkpoint(inter, hidden, seed=s, device=device) for s in (1, 2)]
    down = _checkpoint(hidden, inter, seed=3, device=device)
    gate_w, up_w, down_w = (_fp32(*pair) for pair in (*pairs, down))
    x = _x(3, hidden, device=device)
    total = 0
    for rank in range(2):
        mlp = Mxfp8ParallelGatedMLP(hidden, inter, _Group(rank), reduce_results=False).to(device)
        for shard_id, pair in enumerate(pairs):
            _fill(mlp.gate_up_proj, pair, shard_id)
        _fill(mlp.down_proj, down)
        process_weights_after_loading(mlp, torch.device(device))
        part = slice(rank * inter // 2, (rank + 1) * inter // 2)
        gate_up = mlp.gate_up_proj(x)
        assert _within_rounding(gate_up, x, torch.cat([gate_w[part], up_w[part]]))
        gate, up = gate_up.chunk(2, dim=-1)
        assert torch.equal(mlp.gate_up_proj(x, glu=True), F.silu(gate) * up)
        total = total + mlp(x).double()
    xd = x.double()
    want = (F.silu(xd @ gate_w.double().t()) * (xd @ up_w.double().t())) @ down_w.double().t()
    assert ((total - want).norm() / want.norm()).item() < (0.05 if device == "cuda" else 0.02)


def test_the_reference_is_the_dequantized_bf16_linear():
    """``kernels: reference``, before and after the load hook, which then holds the weight once."""
    pair = _checkpoint(64, 128)
    for x in (_x(4, 128), _x(4, 128).float()):
        want = F.linear(x, _fp32(*pair).bfloat16().to(x.dtype))
        linear = Mxfp8Linear(128, 64, reference=True)
        _fill(linear, pair)
        assert torch.equal(linear(x), want)
        linear.process_weights_after_loading("cpu")
        assert linear.weight.dtype == torch.bfloat16 and not linear.weight_scale_inv.numel()
        assert linear.quantized_tensors() == {"weight_scale_inv": torch.uint8}
        assert torch.equal(linear(x), want)


@needs_gemm
def test_the_gemm_keeps_bytes_through_a_cast_and_refuses_widths_it_cannot_take():
    pair = _checkpoint(576, 6144, device="cuda")
    linear, x = _loaded(pair, "cuda"), _x(7, 6144, device="cuda")
    before = linear(x)
    linear.to(torch.bfloat16)
    linear.process_weights_after_loading("cuda")  # the root hook may visit twice
    assert linear.quantized_tensors() == dict.fromkeys(("weight", "weight_scale_inv", "weight_scale"), torch.uint8)
    assert torch.equal(linear(x), before)
    # a slice of a wider tensor, and a batch of any rank
    wide = torch.cat([x, x], dim=1)
    assert torch.equal(linear(wide[:, :6144]), before)
    assert torch.equal(linear(x[None]), before[None])
    reference = _loaded(pair, "cuda", reference=True)
    assert reference.weight_scale is None and reference.weight.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="multiple of 128"):
        _loaded(_checkpoint(64, 96, device="cuda"), "cuda")


@needs_gemm
def test_a_wrong_scale_layout_fails_the_bound():
    """The negative control: row-major scales, and those of two weights swizzled apart where the first ends inside a
    128-row tile, are not what the GEMM reads."""
    pair = _checkpoint(576, 6144, device="cuda")
    x = _x(7, 6144, device="cuda")
    linear = _loaded(pair, "cuda")
    assert _within_rounding(linear(x), x, _fp32(*pair))
    padded = torch.zeros_like(linear.weight_scale)
    padded[:pair[1].numel()] = pair[1].flatten()
    linear.weight_scale = padded
    assert not _within_rounding(linear(x), x, _fp32(*pair))

    first, second = _checkpoint(192, 6144, seed=4, device="cuda"), _checkpoint(320, 6144, seed=5, device="cuda")
    both = tuple(torch.cat(parts) for parts in zip(first, second, strict=True))
    linear = _loaded(both, "cuda")
    assert _within_rounding(linear(x), x, _fp32(*both))
    apart = torch.cat([swizzle_block_scales(first[1]), swizzle_block_scales(second[1])])
    linear.weight_scale = apart[:linear.weight_scale.numel()]
    assert not _within_rounding(linear(x), x, _fp32(*both))


# ---------------------------------------------------------------------------
# MLA's fused q_a + kv_a
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("q_lora", [2048, 64], ids=["glm54", "a-tile-spans-both"])
def test_mla_fuses_q_a_and_kv_a(q_lora, device):
    """One GEMM over both projections' rows gives what the two give apart: exactly on the CPU, on the GPU each within
    its rounding, since cuBLASLt picks a kernel by the width. The sources and kv_b go, kv_b dequantized."""
    cfg = Glm52ModelConfig(q_lora_rank=q_lora, num_attention_heads=8, quantization_config=Mxfp8QuantConfig())
    attn = MLAAttention(cfg, kv_key="kv")
    pairs = {"q_a_proj": _checkpoint(q_lora, 6144, seed=1), "kv_a_proj_with_mqa": _checkpoint(576, 6144, seed=2),
             "q_b_proj": _checkpoint(8 * 256, q_lora, seed=3), "o_proj": _checkpoint(6144, 8 * 256, seed=4)}
    if q_lora % 128:
        pairs.pop("q_b_proj")  # K = 64 is no width of the GEMM's; only the fused projection is in question
        attn.q_b_proj = torch.nn.Identity()
    for name, pair in pairs.items():
        _fill(getattr(attn, name), pair)
    kv_b = _fp32(*_checkpoint(8 * (192 + 256), 512, seed=5)).bfloat16()
    attn.kv_b_proj.weight.data = kv_b.clone()
    attn.to(device)
    apart = [_loaded(tuple(t.to(device) for t in pairs[name]), device) for name in ("q_a_proj", "kv_a_proj_with_mqa")]

    names = set(dict(attn.named_parameters()))
    process_weights_after_loading(attn, torch.device(device))
    fused = attn.fused_qkv_a_proj
    assert isinstance(fused, Mxfp8Linear) and (fused.weight_scale is not None) == (device == "cuda")
    assert set(dict(attn.named_parameters())) == names  # the fused weight is derived
    assert attn.q_a_proj.weight.numel() == attn.kv_a_proj_with_mqa.weight_scale_inv.numel() == 0
    assert torch.equal(torch.cat([attn.w_kc, attn.w_vc], dim=1).view(-1, 512).cpu(), kv_b)

    x = _x(6, 6144, device=device)
    got, want = attn._qkv_a(x), torch.cat([linear(x) for linear in apart], dim=1)
    w = torch.cat([_fp32(*pairs[name]) for name in ("q_a_proj", "kv_a_proj_with_mqa")]).to(device)
    if device == "cpu":
        assert torch.equal(got, want)
    assert _within_rounding(got, x, w) and _within_rounding(want, x, w)


# ---------------------------------------------------------------------------
# torch.compile and CUDA graphs
# ---------------------------------------------------------------------------


@needs_gemm
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_a_captured_mlp_replays_changed_inputs(compiled):
    pairs = [_checkpoint(1024, 6144, seed=s, device="cuda") for s in (1, 2)]
    mlp = Mxfp8ParallelGatedMLP(6144, 1024).to("cuda")
    for shard_id, pair in enumerate(pairs):
        _fill(mlp.gate_up_proj, pair, shard_id)
    _fill(mlp.down_proj, _checkpoint(6144, 1024, seed=3, device="cuda"))
    process_weights_after_loading(mlp, torch.device("cuda"))
    forward = torch.compile(mlp, fullgraph=True) if compiled else mlp
    with torch.inference_mode():
        for tokens in (1, 8, 200):
            static = _x(tokens, 6144, seed=9, device="cuda")
            forward(static)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = forward(static)
            for seed in (10, 11):
                x = _x(tokens, 6144, seed=seed, device="cuda")
                static.copy_(x)
                graph.replay()
                assert torch.equal(out, forward(x)), (tokens, seed)
