"""GLM-5.4 on its MXFP8 and NVFP4 checkpoints, on CPU: a model loaded from one computes what a model loaded from the
same weights dequantized does, through the real engine, with and without MTP, and each TP rank's slice of the experts
adds up to the whole. The GPU's kernels are held to the same in ``test/integration/test_glm_loop_gpu.py``."""
from __future__ import annotations

import dataclasses
import json
import sys
import types
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch.overrides import TorchFunctionMode

from mstar.distributed.communication import CommGroup
from mstar.engine.resources.kv import manager as kv_mod
from mstar.model.glm_loop.components import causal_lm, moe
from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM
from mstar.model.glm_loop.components.moe import BlockScaledSparseMoeBlock
from mstar.model.glm_loop.config import GlmLoopModelConfig
from mstar.model.glm_loop.glm_loop_model import GlmLoopModel
from mstar.model.glm_loop.submodules import GlmLoopLLMSubmodule
from mstar.model.glm_loop.tests.testing import DrawingSampler, LoopEngine, compare, quantized_checkpoint
from mstar.model.glm_loop.weight_loader import build_glm_loop_read_plan
from mstar.model.loader import iterators
from mstar.utils import dense_fp8, low_row_gemm
from mstar.utils.fp8_block import E8M0_DTYPE, FP8_DTYPE

FORMATS = ("mxfp8", "nvfp4")


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(rmsnorm=lambda x, w, eps=1e-6: (
        x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype))
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setattr(kv_mod, "KVTransferManager", _StubTransfer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _tensors(config: GlmLoopModelConfig) -> dict[str, torch.Tensor]:
    """A random unquantized checkpoint of ``config``'s model, MTP layer included."""
    hidden, inter, n = config.hidden_size, config.moe_intermediate_size, config.num_hidden_layers
    out = {}

    def add(name: str, *shape: int, std: float | None = None) -> None:
        gen = torch.Generator().manual_seed(len(out))
        out[name] = torch.randn(shape, generator=gen) * (shape[-1] ** -0.5 if std is None else std)

    def ones(name: str, size: int) -> None:
        out[name] = torch.ones(size)

    root = "model.language_model."
    add(f"{root}embed_tokens.weight", config.vocab_size, hidden, std=1.0)
    add("lm_head.weight", config.vocab_size, hidden)
    ones(f"{root}norm.weight", hidden)
    for cycle in range(2):
        add(f"loop_region_gate_1_{cycle}.weight", 1, hidden)
        out[f"loop_region_gate_1_{cycle}.bias"] = torch.ones(1)
    heads, width = config.num_attention_heads, config.qk_nope_head_dim + config.v_head_dim
    for i in range(n + 1):
        at = f"{root}layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            ones(f"{at}{norm}.weight", hidden)
        ones(f"{at}self_attn.q_a_layernorm.weight", config.q_lora_rank)
        ones(f"{at}self_attn.kv_a_layernorm.weight", config.kv_lora_rank)
        add(f"{at}self_attn.q_a_proj.weight", config.q_lora_rank, hidden)
        add(f"{at}self_attn.kv_a_proj_with_mqa.weight", config.kv_lora_rank + config.qk_rope_head_dim, hidden)
        add(f"{at}self_attn.q_b_proj.weight", heads * config.qk_head_dim, config.q_lora_rank)
        add(f"{at}self_attn.kv_b_proj.weight", heads * width, config.kv_lora_rank)
        add(f"{at}self_attn.o_proj.weight", hidden, heads * config.v_head_dim)
        if i in config.index_layer_ids | {n}:
            add(f"{at}self_attn.indexer.wk.weight", config.index_head_dim, hidden)
            add(f"{at}self_attn.indexer.wq_b.weight", config.index_n_heads * config.index_head_dim, config.q_lora_rank)
            add(f"{at}self_attn.indexer.weights_proj.weight", config.index_n_heads, hidden)
            ones(f"{at}self_attn.indexer.k_norm.weight", config.index_head_dim)
            out[f"{at}self_attn.indexer.k_norm.bias"] = torch.zeros(config.index_head_dim)
        if i < config.first_k_dense_replace:
            mlps = {f"{at}mlp.": config.intermediate_size}
        else:
            add(f"{at}mlp.gate.weight", config.n_routed_experts, hidden)
            add(f"{at}mlp.gate.e_score_correction_bias", config.n_routed_experts, std=0.05)
            mlps = {f"{at}mlp.shared_experts.": inter} | {
                f"{at}mlp.experts.{e}.": inter for e in range(config.n_routed_experts)}
        for mlp, size in mlps.items():
            add(f"{mlp}gate_proj.weight", size, hidden)
            add(f"{mlp}up_proj.weight", size, hidden)
            add(f"{mlp}down_proj.weight", hidden, size)
    ones(f"{root}layers.{n}.enorm.weight", hidden)
    ones(f"{root}layers.{n}.hnorm.weight", hidden)
    add(f"{root}layers.{n}.eh_proj.weight", hidden, 2 * hidden)
    ones(f"{root}layers.{n}.shared_head.norm.weight", hidden)
    return out


def _pair(weight_format: str, **overrides) -> tuple[GlmLoopModelConfig, dict, GlmLoopModelConfig, dict]:
    """The quantized checkpoint and its config, and the one its weights stand for and that one's."""
    config = GlmLoopModelConfig.reduced_quantized(weight_format, **overrides)
    held, plain = quantized_checkpoint(_tensors(config), config)
    return config, held, GlmLoopModelConfig.reduced(**overrides), plain


def _ids(n: int) -> torch.Tensor:
    return torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(n))


def _logits(config: GlmLoopModelConfig, tensors: dict) -> torch.Tensor:
    engine, ids = LoopEngine(config, iter(tensors.items())), _ids(90)
    engine.prefill({1: ids[:80]})
    engine.feed({1: ids[80:]})
    return engine.logits(1)


# -- the model ------------------------------------------------------------------------------------

@pytest.mark.parametrize("weight_format", FORMATS)
def test_a_quantized_checkpoint_computes_what_it_stands_for(weight_format):
    config, held, plain_config, plain = _pair(weight_format)
    ours, want = _logits(config, held), _logits(plain_config, plain)
    result = compare(ours, want)
    print(f"PARITY | {weight_format} against its weights dequantized | {result}")
    assert result.within(1e-4, 1 - 1e-8), result
    # quantizing moved the weights: the check reads the checkpoint's values, not the ones it was made from
    assert not compare(ours, _logits(plain_config, _tensors(plain_config))).within(1e-3, 1 - 1e-6)


def test_dense_bf16_runs_the_same_checkpoint_from_dequantized_linears():
    """What Blackwell serves an fp8 checkpoint with: its experts stay quantized, and no dense linear does."""
    config, held, _, _ = _pair("mxfp8")
    bf16 = dataclasses.replace(config, dense_bf16=True)
    assert config.dense_fp8 and config.fp8_shared_expert and not bf16.dense_fp8 and not bf16.fp8_shared_expert
    model = LoopEngine(bf16, iter(held.items())).lm
    assert {type(m).__name__ for m in model.modules()}.isdisjoint({"Mxfp8Linear", "Fp8Linear"})
    assert model.model.layers[-1].mlp.experts.down_proj_packed.dtype == torch.uint8
    # MXFP8's values and power-of-two scales are exact in bf16
    result = compare(_logits(bf16, held), _logits(config, held))
    assert result.within(1e-4, 1 - 1e-8), result


DENSE = "model.language_model.layers.0.self_attn.q_b_proj."


def _dense_bf16(weight_format: str, change=lambda name, tensor: tensor) -> dict[str, torch.Tensor]:
    """What Blackwell's model holds after loading ``weight_format``'s checkpoint, each tensor through ``change``, which
    drops one by returning None."""
    if weight_format == "fp8":
        config = GlmLoopModelConfig.reduced_fp8()
        held, _ = quantized_checkpoint(_tensors(config), config)
    else:
        config, held, _, _ = _pair(weight_format)
    config = dataclasses.replace(config, dense_bf16=True, dtype=torch.bfloat16)
    lm = GlmLoopForCausalLM(config).to(config.dtype)
    changed = ((name, change(name, tensor)) for name, tensor in held.items())
    lm.load_weights((name, tensor) for name, tensor in changed if tensor is not None)
    return lm.state_dict()


@pytest.mark.parametrize("weight_format", ["fp8", "mxfp8"])
def test_dense_bf16_reads_a_weight_stored_as_bytes_as_its_e4m3_one(weight_format):
    native = _dense_bf16(weight_format)
    as_bytes = _dense_bf16(weight_format, lambda name, tensor: (
        tensor.view(torch.uint8) if tensor.dtype == FP8_DTYPE else tensor))
    assert native["model.layers.0.self_attn.q_b_proj.weight"].dtype == torch.bfloat16
    assert native.keys() == as_bytes.keys()
    for name, tensor in native.items():
        assert torch.equal(as_bytes[name], tensor), name


@pytest.mark.parametrize("weight_format, change, error, message", [
    *((weight_format, {f"{DENSE}weight": lambda t: t.view(torch.uint8), f"{DENSE}weight_scale_inv": lambda t: None},
       ValueError, "unpaired") for weight_format in ("fp8", "mxfp8")),
    ("mxfp8", {f"{DENSE}weight_scale_inv": lambda t: t.view(FP8_DTYPE)}, TypeError, "float8_e4m3fn"),
    ("mxfp8", {f"{DENSE}weight_scale_inv": lambda t: t.float()}, TypeError, "float32"),
    ("mxfp8", {f"{DENSE}weight_scale_inv": lambda t: t[:, :-1]}, ValueError, "does not match weight"),
    # NVFP4's checkpoint stores its dense linears in bf16, and only its experts as bytes
    ("nvfp4", {f"{DENSE}weight": lambda t: t.to(FP8_DTYPE).view(torch.uint8)}, ValueError, "q_b_proj.weight is fp8"),
], ids=["fp8-no-scales", "mxfp8-no-scales", "e4m3-scales", "fp32-scales", "short-scales", "nvfp4-bytes"])
def test_dense_bf16_refuses_what_the_fp8_linears_did(weight_format, change, error, message):
    with pytest.raises(error, match=message):
        _dense_bf16(weight_format, lambda name, tensor: change.get(name, lambda t: t)(tensor))


@pytest.mark.parametrize("wrong", [
    "nibbles swapped", "gate and up swapped", "scale_2 doubled", "scale bytes off by one"])
def test_a_misread_checkpoint_is_told_apart(wrong):
    config, held, plain_config, plain = _pair("mxfp8" if "bytes" in wrong else "nvfp4")

    def misread(name: str, tensor: torch.Tensor) -> torch.Tensor:
        if ".experts." not in name:
            return tensor
        if wrong == "nibbles swapped" and tensor.dtype == torch.uint8:
            return (tensor >> 4) | (tensor << 4)
        if wrong == "gate and up swapped":
            other = {"gate_proj": "up_proj", "up_proj": "gate_proj"}.get(name.split(".")[-2])
            return tensor if other is None else held[name.replace(name.split(".")[-2], other)]
        if wrong == "scale_2 doubled" and name.endswith("weight_scale_2"):
            return 2 * tensor
        if wrong == "scale bytes off by one" and name.endswith("weight_scale_inv"):
            return tensor + 1
        return tensor

    result = compare(_logits(config, {k: misread(k, v) for k, v in held.items()}), _logits(plain_config, plain))
    assert result.max_abs > 1e-2, result


@pytest.mark.parametrize("weight_format", FORMATS)
@pytest.mark.parametrize("k", [1, 3])
def test_mtp_on_a_quantized_checkpoint_replies_as_plain_decode(weight_format, k):
    """The MTP layer's experts are MXFP8 like the trunk's in one checkpoint, and bf16 beside NVFP4 ones in the other."""
    prompts = {1: _ids(30), 2: _ids(70)}
    replies = {}
    for drafts in (0, k):
        config, held, _, _ = _pair(weight_format, mtp_num_draft_tokens=drafts)
        n = config.num_hidden_layers
        held = {key: value for key, value in held.items() if drafts or f".layers.{n}." not in key}
        replies[drafts] = LoopEngine(config, iter(held.items()), sampler=DrawingSampler()).generate(prompts, 24)
    assert replies[k] == replies[0] and all(len(set(reply)) > 5 for reply in replies[0].values())


# -- the block ------------------------------------------------------------------------------------

def _group(rank: int, size: int) -> SimpleNamespace:
    return SimpleNamespace(rank=rank, world_size=size, all_reduce=lambda x: x)


@pytest.mark.parametrize("weight_format", FORMATS)
@pytest.mark.parametrize("sliced", [False, True], ids=["whole tensors", "read-plan slices"])
def test_the_ranks_partials_add_up(weight_format, sliced):
    """Four ranks, each with its quarter of every expert, from the whole tensors or from the slices the TP read plan
    names: the same bytes, and partial sums that add up to one rank's output."""
    config, held, _, _ = _pair(weight_format, moe_intermediate_size=128)
    layer = "model.language_model.layers.4.mlp."

    def block(rank: int, size: int) -> BlockScaledSparseMoeBlock:
        lm = GlmLoopForCausalLM(config, comm_group=None)
        out = lm.model.layers[4].mlp = moe.build_mlp_for_layer(config, 4, comm_group=_group(rank, size))
        params = dict(out.named_parameters())
        _, specs = build_glm_loop_read_plan(held, config, rank, size)
        for key, tensor in held.items():
            if not key.startswith(layer + "experts.") or key.endswith("input_scale"):
                continue
            _, expert, proj, part = key.removeprefix(layer).split(".")
            if sliced and key in specs:
                dim, start, stop = specs[key]
                tensor = tensor.narrow(dim, start, stop - start)
            suffix = next(s for s, p in config.expert_parts(weight_format).items() if p.tensor == part)
            target = "down_proj" if proj == "down_proj" else "gate_up_proj"
            param = params[f"experts.{target}{suffix}"]
            param.weight_loader(param, tensor, f"{proj.removesuffix('_proj')}:{expert}")
        out.gate.weight.data.copy_(held[layer + "gate.weight"])
        out.gate.e_score_correction_bias.data.copy_(held[layer + "gate.e_score_correction_bias"])
        out.process_weights_after_loading()
        return out

    x = torch.randn(40, config.hidden_size, generator=torch.Generator().manual_seed(1))
    whole = block(0, 1)
    ranks = [block(rank, 4) for rank in range(4)]
    torch.testing.assert_close(sum(each._routed(x) for each in ranks), whole._routed(x), rtol=1e-5, atol=1e-6)
    assert (ranks[0]._routed(x) - whole._routed(x)).abs().max() > 1e-2, "one rank gave the whole sum"


def test_an_expert_whose_gate_and_up_have_two_scales_is_refused():
    config, held, _, _ = _pair("nvfp4")
    held["model.language_model.layers.4.mlp.experts.2.up_proj.weight_scale_2"] *= 2
    with pytest.raises(ValueError, match="different weight_scale_2"):
        LoopEngine(config, iter(held.items()))


@pytest.mark.parametrize("value, other", [(0.0, None), (float("nan"), None), (0.02, 0.03)])
def test_an_input_scale_the_export_would_not_write_is_refused(value, other):
    config, held, _, _ = _pair("nvfp4")
    expert = "model.language_model.layers.4.mlp.experts.2."
    held[f"{expert}gate_proj.input_scale"] = torch.tensor(value)
    held[f"{expert}up_proj.input_scale"] = torch.tensor(value if other is None else other)
    with pytest.raises(ValueError, match="input_scale is not positive, or its gate's and up's differ"):
        GlmLoopForCausalLM(config).load_weights(iter(held.items()))


@pytest.mark.parametrize("weight_format", FORMATS)
def test_a_cast_to_bf16_leaves_the_experts_bytes_and_their_loaders(weight_format):
    config, held, _, _ = _pair(weight_format)
    lm = GlmLoopForCausalLM(config).to(torch.bfloat16)
    lm.load_weights(iter(held.items()))
    experts = lm.model.layers[4].mlp.experts
    name = "model.language_model.layers.4.mlp.experts.3.up_proj."
    assert torch.equal(experts.gate_up_proj_packed[3, 1::2], held[f"{name}weight"].view(torch.uint8))
    scale = held[f"{name}weight_scale" + ("_inv" if weight_format == "mxfp8" else "")]
    assert torch.equal(experts.gate_up_proj_scale[3, 1::2], scale.view(torch.uint8))
    if weight_format == "nvfp4":
        assert experts.gate_up_proj_scale_2.dtype == torch.float32
        assert experts.gate_up_proj_scale_2[3, 1] == held[f"{name}weight_scale_2"]


def test_mxfp8_scales_load_from_bytes_or_native_ue8m0():
    """The dense linears' and the experts' alike. An expert's scales in E4M3 would load as other exponents."""
    config, held, _, _ = _pair("mxfp8")

    def loaded(tensors: dict) -> dict[str, torch.Tensor]:
        lm = GlmLoopForCausalLM(config)
        lm.load_weights(iter(tensors.items()))
        return lm.state_dict()

    def scales_as(dtype: torch.dtype, of: str = "") -> dict:
        return {name: tensor.view(dtype) if name.endswith("weight_scale_inv") and of in name else tensor
                for name, tensor in held.items()}

    as_bytes, native = loaded(scales_as(torch.uint8)), loaded(scales_as(E8M0_DTYPE))
    assert as_bytes.keys() == native.keys() and any(".experts." in name for name in native)
    for name, tensor in as_bytes.items():
        assert torch.equal(native[name], tensor), name
    with pytest.raises(TypeError, match="float8_e4m3fn"):
        loaded(scales_as(FP8_DTYPE, of=".experts."))


# -- where it runs --------------------------------------------------------------------------------

def test_only_blackwell_gpus_serve_the_block_scaled_experts(monkeypatch):
    """Refused before 780 GB load, on a GPU without the GEMMs. The reference loop runs anywhere it is asked for."""
    for capability, runs in (((9, 0), False), ((10, 0), True), ((10, 3), True), ((12, 0), False), (None, False)):
        monkeypatch.setattr(moe.current_platform, "cuda_capability", lambda device, got=capability: got)
        assert moe.on_blackwell("cuda:0") is runs and not moe.on_blackwell("cpu")
        checked = []
        fake = types.ModuleType("mstar.utils.block_scaled_moe.experts")
        fake.check_cubins = lambda checked=checked: checked.append(True)
        monkeypatch.setitem(sys.modules, "mstar.utils.block_scaled_moe.experts", fake)
        if runs:
            moe.check_device("nvfp4", "cuda:0", "auto")
            assert checked
        else:
            with pytest.raises(NotImplementedError, match="serve the block-fp8 checkpoint"):
                moe.check_device("nvfp4", "cuda:0", "auto")
        moe.check_device("nvfp4", "cuda:0", "reference")
        moe.check_device("nvfp4", "cpu", "auto")
        # the dense linears' format goes by the same GPUs, and the reference kernels keep the checkpoint's
        assert [moe.dense_from_bf16([], *on) for on in (("cuda:0", "auto"), ("cuda:0", "reference"), ("cpu", "auto"))
                ] == [runs, False, False]


class _BuiltError(Exception):
    """Ends a node's build once its modules are there, before their weights go to a GPU."""


def _rank_of_two(rank: int, config: GlmLoopModelConfig, home: str) -> tuple[GlmLoopModel, CommGroup]:
    """``config``'s model and one rank's real gloo group. A collective the other rank never reaches fails at the
    group's timeout."""
    dist.init_process_group("gloo", init_method=f"file://{home}/store", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    group = CommGroup(rank, rank, [0, 1])
    group.cpu_group = dist.group.WORLD
    model = GlmLoopModel(home, config_variant="reduced", tokenizer_mode="byte")
    model.config = config
    return model, group


def _answer(capability: tuple[int, int] | str) -> tuple[int, int]:
    """What a GPU of compute capability ``capability`` answers, or the error of a driver that raises that message."""
    if isinstance(capability, str):
        raise RuntimeError(capability)
    return capability


def _building_rank(rank: int, weight_format: str, capabilities: tuple, home: str) -> None:
    """One of two TP ranks building the text node on the GPU `_answer` gives ``capabilities[rank]``. Saves the kind of
    linear its q_b_proj is, or its error."""
    model, group = _rank_of_two(rank, GlmLoopModelConfig.reduced_fp8() if weight_format == "fp8" else (
        GlmLoopModelConfig.reduced_quantized(weight_format)), home)
    build = causal_lm.GlmLoopForCausalLM

    def built(config, comm_group):
        raise _BuiltError(type(build(config, comm_group=comm_group).model.layers[0].self_attn.q_b_proj).__name__)

    with pytest.MonkeyPatch.context() as patch:
        cubins = types.ModuleType("mstar.utils.block_scaled_moe.experts")
        cubins.check_cubins = lambda: None
        patch.setitem(sys.modules, cubins.__name__, cubins)
        patch.setattr(moe.current_platform, "cuda_capability", lambda device: _answer(capabilities[rank]))
        patch.setattr(causal_lm, "GlmLoopForCausalLM", built)
        try:
            model.get_submodule("LLM", device="cuda:0", tp_group=group)
        except Exception as e:
            ended = str(e) if isinstance(e, _BuiltError) else f"{type(e).__name__}: {e}"
    torch.save(ended, f"{home}/{rank}")
    dist.destroy_process_group()


SM103, HOPPER, SILENT = (10, 3), (9, 0), "the driver query failed"
OTHER = "RuntimeError: the GPU of another rank of this node can't serve the checkpoint's experts"


@pytest.mark.parametrize("weight_format, second, ended", [
    ("fp8", SM103, ("ColumnParallelLinear", "ColumnParallelLinear")),
    ("fp8", HOPPER, ("Fp8Linear", "Fp8Linear")),
    ("fp8", SILENT, ("Fp8Linear", "Fp8Linear")),
    ("mxfp8", SM103, ("ColumnParallelLinear", "ColumnParallelLinear")),
    ("mxfp8", HOPPER, (OTHER, "NotImplementedError: GLM-5.4's mxfp8 experts run on NVIDIA Blackwell")),
    ("nvfp4", SILENT, (OTHER, f"RuntimeError: {SILENT}")),
], ids=["fp8", "fp8-hopper", "fp8-silent", "mxfp8", "mxfp8-hopper", "nvfp4-silent"])
def test_two_ranks_build_one_model_or_none(tmp_path, weight_format, second, ended):
    """Rank 0's GPU is a B300, and rank 1's is ``second``. Each asks its own GPU how to hold the dense linears and
    whether it serves the experts, before it builds. One that settled that alone would run another model than its peer,
    or leave it waiting in the next collective."""
    mp.spawn(_building_rank, args=(weight_format, (SM103, second), str(tmp_path)), nprocs=2)
    ranks = [torch.load(tmp_path / str(rank)) for rank in range(2)]
    assert all(got.startswith(want) for got, want in zip(ranks, ended, strict=True)), ranks


class _HostStorage(TorchFunctionMode):
    """Makes on the host what is asked for on a CUDA device."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "cuda":
            kwargs["device"] = "cpu"
        return func(*args, **kwargs)


def _loading_rank(rank: int, capabilities: tuple, home: str) -> None:
    """One of two TP ranks loading the text node from ``home``'s block-fp8 checkpoint, start to finish, on the GPU
    `_answer` gives ``capabilities[rank]``, the same each time it is asked. The host holds the tensors, and no fp8 GEMM
    runs. Saves what the rank gave each collective, the modules that asked for the capability, and the kind of linear
    its q_b_proj is with how many projections took the low-row GEMMs, or its error."""
    model, group = _rank_of_two(rank, GlmLoopModelConfig.reduced_fp8(dtype=torch.bfloat16), home)
    given, asked = [], []
    all_reduce, read = dist.all_reduce, iterators.iter_safetensors_shards

    def counted(tensor, *args, **kwargs):
        given.append(tensor.tolist())
        return all_reduce(tensor, *args, **kwargs)

    def cuda_capability(device):
        asked.append(sys._getframe(1).f_globals["__name__"])
        return _answer(capabilities[rank])

    with pytest.MonkeyPatch.context() as patch, _HostStorage():
        for name in ("flashinfer.comm", "flashinfer.gemm"):
            patch.setitem(sys.modules, name, None)
        patch.setattr(dense_fp8, "_W8A8_API", False)
        patch.setattr(moe.current_platform, "is_cuda", lambda: True)
        patch.setattr(moe.current_platform, "cuda_capability", cuda_capability)
        patch.setattr(torch.Tensor, "is_cuda", True)
        patch.setattr(torch.cuda, "synchronize", lambda device=None: None)
        patch.setattr(low_row_gemm, "start", lambda weight: None)
        patch.setattr(iterators, "iter_safetensors_shards", lambda *a, **kw: read(*a, **kw | {"device": "cpu"}))
        patch.setattr(dist, "all_reduce", counted)
        try:
            lm = model.get_submodule("LLM", device="cuda:0", tp_group=group).language_model
            ended = (type(lm.model.layers[0].self_attn.q_b_proj).__name__,
                     sum(each.takes_low_rows for each in lm.decode_projections()))
        except Exception as e:
            ended = f"{type(e).__name__}: {e}"
    torch.save((given, sorted({name.rpartition(".")[2] for name in asked}), ended), f"{home}/{rank}")
    dist.destroy_process_group()


@pytest.mark.parametrize("second, asked, ended", [
    # all but the q_b_projs, whose 48 inputs those kernels don't take
    (SM103, ["low_row_gemm", "moe"], ("ColumnParallelLinear", 18)),
    (HOPPER, ["dense_fp8", "low_row_gemm", "moe"], ("Fp8Linear", 0)),
    (SILENT, ["dense_fp8", "low_row_gemm", "moe"], ("Fp8Linear", 0)),
], ids=["blackwell", "hopper", "silent"])
def test_two_ranks_load_one_model_whatever_one_gpu_answers(tmp_path, second, asked, ended):
    """Rank 0's GPU is a B300, and rank 1's is ``second``. A driver query that fails keeps failing: in the vote on the
    dense linears, then as the FP8 linears it left finalize their weights, then as the low-row GEMMs are picked. Rank 1
    gets through each, or rank 0 waits in the next collective for a rank that has raised."""
    config = GlmLoopModelConfig.reduced_fp8()
    held, _ = quantized_checkpoint(_tensors(config), config)
    save_file({name: tensor.clone().contiguous() for name, tensor in held.items()}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": dict.fromkeys(held, "model.safetensors")}))
    mp.spawn(_loading_rank, args=((SM103, second), str(tmp_path)), nprocs=2)
    ranks = [torch.load(tmp_path / str(rank)) for rank in range(2)]
    assert [each for *_, each in ranks] == [ended, ended], ranks
    # the vote on the dense linears, and the one on each projection's low-row GEMM
    assert [[len(values) for values in given] for given, *_ in ranks] == [[1, 27]] * 2
    assert ranks[1][1] == asked


@pytest.mark.parametrize("weight_format", FORMATS)
def test_a_block_on_the_reference_loop_keeps_the_node_eager(weight_format):
    """The loop reads which experts a step hit back to the host. Every block is asked: an NVFP4 checkpoint's bf16 MTP
    experts capture, and its trunk's have to as well."""
    config, held, _, _ = _pair(weight_format, mtp_num_draft_tokens=1)
    lm = GlmLoopForCausalLM(config)
    node = GlmLoopLLMSubmodule(lm, config)
    assert node.get_accelerator_graph_configs(torch.device("cpu")) == []
    for module in lm.modules():
        if isinstance(module, BlockScaledSparseMoeBlock):
            module._op = object()
    walks = [each.capture_graph_walk for each in node.get_accelerator_graph_configs(torch.device("cpu"))]
    assert walks == ["decode", "prefill", "chunk"]
