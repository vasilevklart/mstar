"""GLM-5.4's module tree against the tensors its FP8, MXFP8, NVFP4 and BF16 checkpoints hold: every tensor lands on a
parameter of its shape and every parameter is filled, the MTP layer and the vision tower included. On the meta device,
so no weight is read.

``fixtures/glm_loop_checkpoint_tensors.json`` holds the four repositories' safetensors headers at the pinned revisions,
a row for each name pattern, dtype and shape. ``fixtures/glm_loop_config.json`` holds their config.json, which differ
in the quantization config alone: without its lists of modules, of which the NVFP4 one's is written out here.
"""
import dataclasses
import functools
import json
import re
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mstar.model.components.glm_vision import GlmVisionModel  # noqa: E402
from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM  # noqa: E402
from mstar.model.glm_loop.config import (  # noqa: E402
    VISION_TOKENS,
    GlmLoopModelConfig,
    GlmLoopVisionConfig,
    Nvfp4ExpertsQuantConfig,
)
from mstar.model.glm_loop.weight_loader import VISION_PREFIX, build_glm_loop_read_plan, text_keys  # noqa: E402
from mstar.utils.fp8_block import (  # noqa: E402
    Fp8BlockQuantConfig,
    Mxfp8QuantConfig,
    dequantize_fp8_block_weight,
    quantize_fp8_block_weight,
)

FIXTURES = Path(__file__).parent / "fixtures"
HEADERS = json.loads((FIXTURES / "glm_loop_checkpoint_tensors.json").read_text())
CONFIG = json.loads((FIXTURES / "glm_loop_config.json").read_text())
FP8, BF16 = "zai-org/GLM-5.4-FP8", "zai-org/GLM-5.4-BF16"
MXFP8, NVFP4 = "zai-org/GLM-5.4", "RadixArk/GLM-5.4-NVFP4"
REPOS = (FP8, MXFP8, NVFP4, BF16)
# as each repository's model.safetensors.index.json counts them
TENSORS = {FP8: 118980, MXFP8: 118980, NVFP4: 232736, BF16: 59936}
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8}
# the fp8 linears the loader dequantizes under kernels: auto, whose scales end in the bf16 weight; MXFP8's shared
# experts stay as they are
DEQUANTIZED = {
    FP8: re.compile(r"\.(self_attn\.(kv_b_proj|indexer\.(wk|wq_b))|mlp\.shared_experts\.(gate|up|down)_proj)$"),
    MXFP8: re.compile(r"\.self_attn\.(kv_b_proj|indexer\.(wk|wq_b))$"),
}
MTP_LAYER = 78


def _span(spec: str) -> list[int]:
    bounds = [part.partition("-") for part in spec.split(",")]
    return [i for first, _, last in bounds for i in range(int(first), int(last or first) + 1)]


@functools.cache
def _checkpoint(repo: str) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """Every tensor of ``repo``: its dtype and shape, by name."""
    return {
        row["name"].replace("{layer}", str(layer)).replace("{expert}", str(expert)):
            (DTYPES[row["dtype"]], tuple(row["shape"]))
        for row in HEADERS[repo]["patterns"]
        for layer in _span(row.get("layer", "0")) for expert in _span(row.get("expert", "0"))
    }


def _hf_config(repo: str) -> dict:
    quant = CONFIG["quantization_configs"].get(repo)
    if quant is None:
        return CONFIG["config"]
    if repo == NVFP4:
        quant = {**quant, "quantized_layers": {
            f"model.language_model.layers.{layer}.mlp.experts.{i}.{proj}_proj": {
                "group_size": 16, "quant_algo": "NVFP4"}
            for layer in range(3, MTP_LAYER) for i in range(256) for proj in ("gate", "up", "down")}}
    return {**CONFIG["config"], "quantization_config": quant}


def _config(repo: str, **changes) -> GlmLoopModelConfig:
    """``repo``'s config with its MTP layer built."""
    return dataclasses.replace(GlmLoopModelConfig.from_hf_config(_hf_config(repo)), **{
        "mtp_num_draft_tokens": 1, **changes})


def _text_model(config: GlmLoopModelConfig) -> GlmLoopForCausalLM:
    """The text node's module as `GlmLoopModel` builds it, before its weights."""
    with torch.device("meta"):
        model = GlmLoopForCausalLM(config)
    return model.to(torch.bfloat16)


def _tower(repo: str) -> GlmVisionModel:
    with torch.device("meta"):
        tower = GlmVisionModel(GlmLoopVisionConfig.from_hf_config(_hf_config(repo)), VISION_TOKENS)
    return tower.to(torch.bfloat16)


def _stream(tensors: dict[str, tuple[torch.dtype, tuple[int, ...]]]):
    return ((name, torch.empty(shape, dtype=dtype, device="meta")) for name, (dtype, shape) in tensors.items())


def _sources(name: str, param: torch.Tensor, config: GlmLoopModelConfig, repo: str) -> dict[str, tuple[int, ...]]:
    """The tensors of ``repo`` the text parameter ``name`` is filled from, with the shapes ``param``'s gives them, and
    those the loader checks beside them."""
    shape = tuple(param.shape)
    if gate := re.fullmatch(r"model\.loop_damp_gates\.(\d)\.(weight|bias)", name):
        return {f"loop_region_gate_1_{gate[1]}.{gate[2]}": shape}
    if name.startswith("mtp."):
        name = f"model.layers.{MTP_LAYER}." + name.removeprefix("mtp.").removeprefix("transformer_layer.")
    if name.startswith("model."):
        name = "model.language_model." + name.removeprefix("model.")
    name = name.replace(".shared_expert.", ".shared_experts.")
    if experts := re.fullmatch(r"(.*\.experts)\.(gate_up_proj|down_proj)(_\w+)?", name):
        layer = int(re.search(r"layers\.(\d+)\.", name)[1])
        parts = {
            "nvfp4": {"_packed": "weight", "_scale": "weight_scale", "_scale_2": "weight_scale_2"},
            "mxfp8": {"_packed": "weight", "_scale": "weight_scale_inv"},
            "fp8": {"_fp8": "weight", "_scale_inv": "weight_scale_inv"}, "bf16": {None: "weight"},
        }[config.expert_format(layer)]
        projs = ["down_proj"] if experts[2] == "down_proj" else ["gate_proj", "up_proj"]
        keys = [f"{experts[1]}.{i}.{proj}." for i in range(shape[0]) for proj in projs]
        if experts[3] == "_scale_2":
            # beside each projection's scale its calibrated input scale, which the loader checks and drops
            return {key + part: () for key in keys for part in ("weight_scale_2", "input_scale")}
        return {key + parts[experts[3]]: (shape[1] // len(projs), shape[2]) for key in keys}
    stem, _, leaf = name.rpartition(".")
    out = {name: shape}
    if stem.endswith(".gate_up_proj"):
        mlp = stem.removesuffix("gate_up_proj")
        out = {f"{mlp}{proj}.{leaf}": (shape[0] // 2, *shape[1:]) for proj in ("gate_proj", "up_proj")}
    if repo in DEQUANTIZED and leaf == "weight" and param.is_floating_point():
        block = config.quantization_config.weight_block_size
        out |= {
            f"{key}_scale_inv": tuple(-(-n // b) for n, b in zip(weight, block, strict=True))
            for key, weight in out.items() if DEQUANTIZED[repo].search(key.removesuffix(".weight"))
        }
    return out


def _expected(repo: str) -> dict[str, tuple[int, ...]]:
    """The checkpoint GLM-5.4's modules would be filled by: the text node's tensors, then the tower's."""
    config = _config(repo)
    text = [_sources(name, param, config, repo) for name, param in _text_model(config).named_parameters()]
    vision = {VISION_PREFIX + name: tuple(param.shape) for name, param in _tower(repo).named_parameters()}
    out = {key: shape for each in (*text, vision) for key, shape in each.items()}
    assert len(out) == sum(map(len, text)) + len(vision), "two parameters are filled from one tensor"
    return out


def _differences(expected: dict, held: dict) -> dict[str, list]:
    """What ``held``, a checkpoint, lacks of ``expected``, holds besides it, and holds in another shape."""
    return {
        "missing": sorted(expected.keys() - held.keys()),
        "unexpected": sorted(held.keys() - expected.keys()),
        "reshaped": sorted(key for key in expected.keys() & held.keys() if expected[key] != held[key][1]),
    }


EQUAL = {"missing": [], "unexpected": [], "reshaped": []}


@pytest.mark.parametrize("repo", REPOS)
def test_the_checkpoint_holds_exactly_the_modules_tensors(repo):
    held, expected = _checkpoint(repo), _expected(repo)
    assert len(held) == HEADERS[repo]["tensors"] == TENSORS[repo]
    assert _differences(expected, held) == EQUAL
    assert len(expected) == TENSORS[repo]


def test_the_comparison_finds_each_kind_of_difference():
    """Controls: a tensor dropped, added or reshaped, in the text node or the tower, fails the test above."""
    held, expected = dict(_checkpoint(FP8)), _expected(FP8)
    expert = "model.language_model.layers.40.mlp.experts.17.up_proj.weight_scale_inv"
    del held[expert], held["loop_region_gate_1_1.bias"]
    # layer 27 attends layer 26's picks, so it has no indexer
    held["model.language_model.layers.27.self_attn.indexer.wk.weight"] = (torch.bfloat16, (128, 6144))
    held["model.visual.downsample.weight"] = (torch.bfloat16, (4096, 1024, 2, 2))
    held["model.language_model.layers.78.eh_proj.weight"] = (torch.bfloat16, (12288, 6144))
    assert _differences(expected, held) == {
        "missing": ["loop_region_gate_1_1.bias", expert],
        "unexpected": ["model.language_model.layers.27.self_attn.indexer.wk.weight"],
        "reshaped": ["model.language_model.layers.78.eh_proj.weight", "model.visual.downsample.weight"],
    }


@pytest.mark.parametrize("repo, dense_bf16", [*((repo, False) for repo in REPOS), (FP8, True), (MXFP8, True)])
def test_the_loaders_take_every_tensor_and_fill_every_parameter(repo, dense_bf16):
    """The two nodes' own loaders over the whole checkpoint: the text loader is strict, so a tensor no parameter takes
    or an expert's part that never comes raises, and between them the nodes read each tensor once. ``dense_bf16``: with
    the fp8 checkpoints' dense linears dequantized, as Blackwell serves them."""
    held, model, tower = _checkpoint(repo), _text_model(_config(repo, dense_bf16=dense_bf16)), _tower(repo)
    text = text_keys(held, MTP_LAYER, load_mtp=True)
    vision = [key for key in held if key.startswith(VISION_PREFIX)]
    assert len(text) + len(vision) == len({*text, *vision}) == TENSORS[repo]
    # persistent buffers too: a state dict entry that is no parameter would never be filled
    assert model.load_weights(_stream(held)) == set(model.state_dict())
    assert tower.load_weights(_stream({key: held[key] for key in vision}), VISION_PREFIX) == set(tower.state_dict())

    kept_fp32 = re.compile(r"(e_score_correction_bias|_scale_inv|_scale_2|indexer\.k_norm\.(weight|bias))$")
    for name, param in model.named_parameters():
        dtype = torch.float32 if kept_fp32.search(name) else torch.bfloat16
        if param.dtype != torch.uint8:
            assert param.dtype == dtype, name
        else:
            # a quantized weight or its scales kept as they are, in the container a cast to bf16 leaves alone
            sources = _sources(name, param, _config(repo), repo)
            assert all(held[key][0] in (torch.float8_e4m3fn, torch.uint8) for key in sources), name
    kept = sum(param.dtype == torch.uint8 for param in model.parameters())
    # gate_up and down of 76 MoE layers' experts and of 3 dense MLPs, and 4 projections of 79 attentions
    dense, shared = (0, 0) if dense_bf16 else (2 * 3 + 4 * 79, 2 * 76)
    assert kept == {
        FP8: 2 * 76 + dense,
        # and of 76 shared experts, each a weight and its scales
        MXFP8: 2 * (2 * 76 + shared + dense),
        # the trunk's experts alone, each a weight and its scales
        NVFP4: 2 * 2 * 75, BF16: 0,
    }[repo]
    formats = {type(layer.mlp).__name__: i for i, layer in enumerate(model.model.layers)}
    if repo in (MXFP8, NVFP4):
        assert formats["BlockScaledSparseMoeBlock"] == 77 and "Glm52SparseMoeBlock" not in formats
        draft = type(model.mtp.transformer_layer.mlp).__name__
        assert draft == ("BlockScaledSparseMoeBlock" if repo == MXFP8 else "Glm52SparseMoeBlock")


# the first layers of the checkpoint, in a loop of their own: an MTP-less model a control can load in no time
SHORT = dict(num_hidden_layers=7, loop_prelude_layers=3, loop_layers=2, loop_coda_layers=2, mtp_num_draft_tokens=0)


def _short(repo: str = FP8) -> dict:
    return {key: value for key, value in _checkpoint(repo).items()
            if (m := re.search(r"language_model\.layers\.(\d+)\.", key)) is None or int(m[1]) < 7}


def _short_config(repo: str) -> GlmLoopModelConfig:
    config = _config(repo, **SHORT)
    if repo == NVFP4:
        config.quantization_config = Nvfp4ExpertsQuantConfig(layers=frozenset(range(3, 7)))
    return config


@pytest.mark.parametrize("repo", [FP8, MXFP8, NVFP4])
def test_a_short_load_passes_before_the_controls_change_it(repo):
    model = _text_model(_short_config(repo))
    assert model.load_weights(_stream(_short(repo))) == set(model.state_dict())


LAYERS = "model.language_model.layers"


@pytest.mark.parametrize("change, message", [
    # an expert's part, which a check of whole parameters would not miss: 255 others fill it
    ({f"{LAYERS}.4.mlp.experts.17.up_proj.weight": None}, "up:17"),
    ({f"{LAYERS}.4.mlp.experts.255.down_proj.weight_scale_inv": None}, "down:255"),
    ({f"{LAYERS}.5.mlp.gate.e_score_correction_bias": None}, "e_score_correction_bias"),
    ({"loop_region_gate_1_1.bias": None}, "loop_damp_gates.1.bias"),
    # the scales of a weight the loader dequantizes
    ({f"{LAYERS}.6.self_attn.indexer.wk.weight_scale_inv": None}, "unpaired"),
    ({"loop_region_gate_1_2.bias": (torch.bfloat16, (1,))}, "loop_region_gate_1_2.bias"),
    ({f"{LAYERS}.4.self_attn.indexer.k_norm.bias": (torch.bfloat16, (128,))}, "indexer.k_norm.bias"),
    ({f"{LAYERS}.4.mlp.shared_experts.gate_proj.weight": (torch.float8_e4m3fn, (2048, 4096))}, "scale_inv shape"),
    ({f"{LAYERS}.0.self_attn.q_a_layernorm.weight": (torch.bfloat16, (512,))}, "shape mismatch"),
    ({f"{LAYERS}.4.mlp.experts.9.gate_proj.weight": (torch.float8_e4m3fn, (1024, 6144))}, "expected the full 2048"),
], ids=["expert-weight", "expert-scale", "router-bias", "loop-gate", "dequantized-scale", "stray-loop-gate",
        "indexer-on-a-shared-layer", "reshaped-shared-expert", "reshaped-norm", "reshaped-expert"])
def test_the_text_loader_refuses_a_dropped_added_or_reshaped_tensor(change, message):
    held = {key: value for key, value in {**_short(), **change}.items() if value is not None}
    with pytest.raises((ValueError, AssertionError), match=re.escape(message)):
        _text_model(_config(FP8, **SHORT)).load_weights(_stream(held))


EXPERT = f"{LAYERS}.4.mlp.experts.17"


@pytest.mark.parametrize("repo, change, message", [
    (MXFP8, {f"{EXPERT}.up_proj.weight_scale_inv": None}, "up:17"),
    (MXFP8, {f"{EXPERT}.up_proj.weight_scale_inv": (torch.uint8, (2048, 96))}, "shape (2048, 96)"),
    # block fp8's fp32 scales under an mxfp8 config
    (MXFP8, {f"{EXPERT}.down_proj.weight_scale_inv": (torch.float32, (6144, 64))}, "torch.float32"),
    (MXFP8, {f"{LAYERS}.4.mlp.shared_experts.up_proj.weight_scale_inv": None}, "shared_expert"),
    (NVFP4, {f"{EXPERT}.gate_proj.weight": None}, "gate:17"),
    (NVFP4, {f"{EXPERT}.gate_proj.weight_scale_2": None}, "gate:17"),
    (NVFP4, {f"{EXPERT}.gate_proj.input_scale": None}, "1 NVFP4 expert projections have no input_scale"),
    (NVFP4, {f"{EXPERT}.gate_proj.input_scale": (torch.float32, (2,))}, "is no NVFP4 expert's input scale"),
    (NVFP4, {f"{LAYERS}.4.mlp.shared_experts.up_proj.input_scale": (torch.float32, ())}, "is no NVFP4 expert's"),
    (NVFP4, {f"{EXPERT}.gate_proj.weight": (torch.uint8, (2048, 6144))}, "shape (2048, 6144)"),
    # an NVFP4 layer whose expert came unquantized
    (NVFP4, {f"{EXPERT}.gate_proj.weight": (torch.bfloat16, (2048, 6144))}, "torch.bfloat16"),
    (NVFP4, {f"{LAYERS}.0.mlp.up_proj.weight": (torch.float8_e4m3fn, (12288, 6144))}, "is fp8 or a block scale"),
])
def test_the_quantized_loads_refuse_a_dropped_added_or_reshaped_tensor(repo, change, message):
    held = {key: value for key, value in {**_short(repo), **change}.items() if value is not None}
    with pytest.raises((ValueError, TypeError), match=re.escape(message)):
        _text_model(_short_config(repo)).load_weights(_stream(held))


def _modelopt(**changes) -> dict:
    return {**_hf_config(NVFP4)["quantization_config"], **changes}


def test_the_nvfp4_config_names_the_layers_it_quantizes():
    config = _config(NVFP4)
    assert config.quantization_config.layers == frozenset(range(3, MTP_LAYER))
    assert [config.expert_format(i) for i in (0, 2, 3, 77, 78)] == [None, None, "nvfp4", "nvfp4", "bf16"]
    assert not config.dense_fp8 and not config.fp8_shared_expert
    assert {_config(MXFP8).expert_format(i) for i in (3, 78)} == {"mxfp8"} and _config(MXFP8).fp8_shared_expert
    assert {_config(FP8).expert_format(i) for i in (3, 78)} == {"fp8"} and not _config(FP8).fp8_shared_expert


@pytest.mark.parametrize("change, message", [
    ({"kv_cache_quant_algo": "FP8"}, "kv_cache_quant_algo"),
    ({"quantized_layers": {}}, "no quantized_layers"),
    ({"quantized_layers": {f"{LAYERS}.4.self_attn.o_proj": {"quant_algo": "NVFP4"}}}, "routed experts alone"),
    ({"quantized_layers": {f"{EXPERT}.up_proj": {"quant_algo": "FP8"}}}, "routed experts alone"),
])
def test_a_modelopt_config_the_loader_was_not_written_for_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        GlmLoopModelConfig.from_hf_config({**_hf_config(NVFP4), "quantization_config": _modelopt(**change)})


def _nvfp4_experts(experts, projections=("gate", "up", "down"), layers=(3, 4)) -> dict:
    return {f"{LAYERS}.{layer}.mlp.experts.{i}.{proj}_proj": {"quant_algo": "NVFP4"}
            for layer in layers for i in experts for proj in projections}


@pytest.mark.parametrize("quantized, layers", [
    (_nvfp4_experts([17], ["up"]), "[3, 4]"), (_nvfp4_experts([0]), "[3, 4]"), (_nvfp4_experts(range(255)), "[3, 4]"),
    (_nvfp4_experts(range(1, 257)), "[3, 4]"), (_nvfp4_experts(range(256), ["gate", "up"]), "[3, 4]"),
    ({**_nvfp4_experts(range(256)), **_nvfp4_experts([256], layers=[4])}, "[4]"),
    ({**_nvfp4_experts(range(256), layers=[3]), **_nvfp4_experts(range(3), layers=[4])}, "[4]"),
], ids=["one projection", "one expert", "one short", "ids off by one", "no down", "one past", "one layer"])
def test_a_layer_whose_experts_are_not_all_nvfp4_is_refused(quantized, layers):
    """Also where every layer lacks the same ones, or holds as many projections as it should under other ids."""
    with pytest.raises(ValueError, match=re.escape(f"layers {layers} are not every projection of experts 0 to 255")):
        GlmLoopModelConfig.from_hf_config({
            **_hf_config(NVFP4), "quantization_config": _modelopt(quantized_layers=quantized)})


def test_a_second_next_token_layer_is_refused():
    stray = {f"{LAYERS}.79.enorm.weight": (torch.bfloat16, (6144,))}
    with pytest.raises(ValueError, match="one next-token layer"):
        _text_model(_config(BF16)).load_weights(_stream(stray))


def test_fp8_tensors_without_a_quantization_config_are_refused():
    with pytest.raises(ValueError, match="no quantization_config"):
        _text_model(_config(BF16, **SHORT)).load_weights(_stream(_short()))


def test_a_model_that_drafts_nothing_reads_neither_the_mtp_layer_nor_the_tower():
    config = _config(FP8, mtp_num_draft_tokens=0)
    keys, _ = build_glm_loop_read_plan(_checkpoint(FP8), config, tp_rank=0, tp_size=1)
    left_out = _checkpoint(FP8).keys() - keys
    assert {key.split(".")[1] if key.startswith(VISION_PREFIX) else key.split(".")[3] for key in left_out} == {
        "visual", str(MTP_LAYER)}
    model = _text_model(config)
    assert model.mtp is None
    assert model.load_weights(_stream(_checkpoint(FP8))) == set(model.state_dict())


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("repo", [FP8, MXFP8, NVFP4])
def test_the_ranks_slices_tile_every_expert_tensor(tp_size, repo):
    """The TP fast read path: each quantized expert's tensor is cut once across the ranks, along its intermediate dim,
    and every other tensor is read whole, with an expert's scalars and the NVFP4 checkpoint's bf16 MTP experts."""
    held, config = _checkpoint(repo), _config(repo)
    plans = [build_glm_loop_read_plan(held, config, rank, tp_size, load_mtp=True) for rank in range(tp_size)]
    assert all(keys == set(text_keys(held, MTP_LAYER, load_mtp=True)) for keys, _ in plans)
    assert plans[0][1].keys() == {
        key for key in plans[0][0] if ".experts." in key and held[key][1] and held[key][0] != torch.bfloat16}
    assert len(plans[0][1]) == {FP8: 76, MXFP8: 76, NVFP4: 75}[repo] * 256 * 3 * 2
    for key in plans[0][1]:
        cuts = [specs[key] for _, specs in plans]
        (dim,) = {dim for dim, _, _ in cuts}
        assert dim == (1 if ".down_proj." in key else 0)
        assert [start for _, start, _ in cuts] == [0, *(stop for _, _, stop in cuts[:-1])]
        assert cuts[-1][2] == held[key][1][dim]


def _filled(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def test_each_tensor_loads_where_the_forward_reads_it():
    """The reduced model from a checkpoint of random values: gate and up each in their half, each expert at its index,
    each cycle's gate at its cycle, and the MTP layer's under ``mtp``."""
    config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=1)
    model = GlmLoopForCausalLM(config)
    layer, tensors = config.num_hidden_layers, {}
    for name, param in model.named_parameters():
        for key, shape in _sources(name, param, config, BF16).items():
            key = key.replace(f"layers.{MTP_LAYER}.", f"layers.{layer}.")
            tensors[key] = _filled(shape, param.dtype, len(tensors))
    assert model.load_weights(iter(tensors.items())) == set(model.state_dict())

    prefix, params = "model.language_model.layers", dict(model.named_parameters())
    for cycle in range(2):
        gate = params[f"model.loop_damp_gates.{cycle}.weight"]
        assert torch.equal(gate, tensors[f"loop_region_gate_1_{cycle}.weight"])
    for module, at in (("model.layers.4", 4), ("mtp.transformer_layer", layer)):
        experts, inner = params[f"{module}.mlp.experts.gate_up_proj"], config.moe_intermediate_size
        for i in range(config.n_routed_experts):
            assert torch.equal(experts[i, :inner], tensors[f"{prefix}.{at}.mlp.experts.{i}.gate_proj.weight"])
            assert torch.equal(experts[i, inner:], tensors[f"{prefix}.{at}.mlp.experts.{i}.up_proj.weight"])
            assert torch.equal(params[f"{module}.mlp.experts.down_proj"][i],
                               tensors[f"{prefix}.{at}.mlp.experts.{i}.down_proj.weight"])
        shared = params[f"{module}.mlp.shared_expert.gate_up_proj.weight"]
        assert torch.equal(shared, torch.cat([
            tensors[f"{prefix}.{at}.mlp.shared_experts.{proj}_proj.weight"] for proj in ("gate", "up")]))
    assert torch.equal(params["mtp.shared_head.norm.weight"], tensors[f"{prefix}.{layer}.shared_head.norm.weight"])


def test_an_fp8_checkpoint_loads_kept_and_dequantized_weights():
    """The reduced FP8 model: a linear that stays fp8 holds the checkpoint's bytes and scales, and one the loader
    dequantizes the bf16 product of the two."""
    config = GlmLoopModelConfig.reduced_fp8(mtp_num_draft_tokens=1)
    model, block = GlmLoopForCausalLM(config), config.quantization_config.weight_block_size
    layer, tensors = config.num_hidden_layers, {}
    shapes = {
        key.replace(f"layers.{MTP_LAYER}.", f"layers.{layer}."): (shape, param.dtype)
        for name, param in model.named_parameters() for key, shape in _sources(name, param, config, FP8).items()
    }
    # a kept expert's or linear's weight and scales are parameters of their own, so every fp8 pair is in `shapes`
    for i, (key, (shape, dtype)) in enumerate(shapes.items()):
        if f"{key}_scale_inv" in shapes:
            tensors[key], tensors[f"{key}_scale_inv"] = quantize_fp8_block_weight(
                _filled(shape, torch.float32, i), block)
        elif not key.endswith("_scale_inv"):
            tensors[key] = _filled(shape, dtype, i)
    assert tensors.keys() == shapes.keys()
    assert model.load_weights(iter(tensors.items())) == set(model.state_dict())

    params = dict(model.named_parameters())
    for module, at in (("model.layers.0", 0), ("mtp.transformer_layer", layer)):
        prefix = f"model.language_model.layers.{at}.self_attn"
        kept, sent = f"{module}.self_attn.o_proj.weight", f"{prefix}.o_proj.weight"
        assert torch.equal(params[kept], tensors[sent].view(torch.uint8))
        assert torch.equal(params[f"{kept}_scale_inv"], tensors[f"{sent}_scale_inv"])
        for name in ("kv_b_proj", "indexer.wk", "indexer.wq_b"):
            whole = dequantize_fp8_block_weight(
                tensors[f"{prefix}.{name}.weight"], tensors[f"{prefix}.{name}.weight_scale_inv"], block)
            assert torch.equal(params[f"{module}.self_attn.{name}.weight"], whole.float()), name
    experts = params["model.layers.4.mlp.experts.gate_up_proj_fp8"]
    up = tensors["model.language_model.layers.4.mlp.experts.3.up_proj.weight"]
    assert torch.equal(experts[3, config.moe_intermediate_size:], up.view(torch.uint8))


def test_the_config_reads_the_checkpoints_geometry():
    """The defaults are the released model, whose loop runs 106 layers over 78, with 21 indexers and the MTP
    layer's."""
    kinds = {FP8: Fp8BlockQuantConfig, MXFP8: Mxfp8QuantConfig, NVFP4: Nvfp4ExpertsQuantConfig, BF16: type(None)}
    for repo in REPOS:
        config = GlmLoopModelConfig.from_hf_config(_hf_config(repo))
        assert type(config.quantization_config) is kinds[repo]
        assert dataclasses.replace(config, quantization_config=None) == GlmLoopModelConfig()
        assert GlmLoopVisionConfig.from_hf_config(_hf_config(repo)) == GlmLoopVisionConfig()
    steps = list(config.schedule)
    assert len(steps) == 106 and {step.layer for step in steps} == set(range(78))
    assert len(config.index_layer_ids) == 21
    assert _config(BF16).index_layer_ids - config.index_layer_ids == {MTP_LAYER}
