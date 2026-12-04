"""Inkling 2's text stack against Transformers' reference on a tiny looped config, on the CPU in fp32.

The reference ships in Transformers 5.24 and later; the comparisons with it skip on an older one. The rest (the stack
against itself step by step, the checkpoint formats, the loader) runs everywhere.
"""
import json

import pytest
import torch

from mstar.model.inkling2.config import Inkling2Config
from mstar.model.inkling2.language_model import DenseState, Inkling2TextModel, keeps_fp32
from mstar.model.inkling2.quant import (
    dequantize_mxfp8,
    dequantize_nvfp4,
    e4m3_table,
    quantize_nvfp4,
)
from mstar.model.inkling2.weight_loader import load_text_weights

HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 32, 4, 2, 8
LAYERS, GLOBAL = 8, (3, 7)
TEXT = {
    "vocab_size": 128, "unpadded_vocab_size": 100, "hidden_size": HIDDEN, "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
    "swa_num_attention_heads": HEADS, "swa_num_key_value_heads": KV_HEADS, "swa_head_dim": HEAD_DIM,
    "local_layer_ids": [i for i in range(LAYERS) if i not in GLOBAL],
    # a window and a bias extent shorter than the prompts, and a floor the positions pass
    "sliding_window_size": 6, "d_rel": 4, "rel_extent": 5, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 3.0, "rel_l2_clip_threshold": 2.0, "sconv_kernel_size": 4,
    # an MXFP8 block is 32 values, so the experts' widths are multiples of it
    "n_layers_per_attn_res_block": 2, "n_routed_experts": 6, "num_experts_per_tok": 2, "intermediate_size": 32,
    "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0, "final_logit_softcapping": 30.0,
    "model_max_length": 4096,
    "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 4, "is_varloop": False},
}
RAW = {"model_type": "inkling2_loop", "eos_token_id": 99, "text_config": TEXT}
UNLOOPED = {"model_type": "inkling2", "eos_token_id": 99,
            "text_config": {k: v for k, v in TEXT.items() if k != "loop_config"}}


def _randomized(model: Inkling2TextModel, seed: int = 0) -> Inkling2TextModel:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            # norms and clip scales near one, everything else spread enough that every term moves the output
            if name.endswith(("norm.weight", "clip.scale")):
                param.copy_(1.0 + 0.2 * torch.randn(param.shape, generator=gen))
            else:
                param.copy_(0.3 * torch.randn(param.shape, generator=gen))
    return model.eval()


def _logits(model: Inkling2TextModel, state: DenseState, steps: list[dict[int, torch.Tensor]]) -> dict[int, list]:
    """Run ``steps`` (each: row -> its ids this step) and return each row's logits, step by step."""
    out: dict[int, list] = {}
    with torch.no_grad():
        for step in steps:
            state.begin_step({row: len(ids) for row, ids in step.items()})
            logits = model.logits(model(model.embed_tokens(torch.cat(list(step.values()))), state))
            offset = 0
            for row, ids in step.items():
                out.setdefault(row, []).append(logits[offset:offset + len(ids)])
                offset += len(ids)
    return out


def test_visits_number_the_passes_past_the_stack():
    config = Inkling2Config.from_dict(RAW)
    assert config.num_visits == LAYERS + 2 * 4
    assert [config.visit(layer) for layer in range(LAYERS)] == list(range(LAYERS))
    assert [config.visit(layer, 1) for layer in range(2, 6)] == [8, 9, 10, 11]
    assert [config.visit(layer, 2) for layer in range(2, 6)] == [12, 13, 14, 15]
    assert [config.visit_layer(v) for v in range(8, 16)] == [2, 3, 4, 5, 2, 3, 4, 5]
    # layer 3 is global, so its three visits are
    assert sorted(set(range(16)) - config.sliding_visits) == [3, 7, 9, 13]
    with pytest.raises(ValueError, match="no pass"):
        config.visit(1, 1)
    unlooped = Inkling2Config.from_dict(UNLOOPED)
    assert not unlooped.looped and unlooped.num_visits == LAYERS


def test_config_refuses_what_the_stack_is_not_built_for():
    varloop = json.loads(json.dumps(RAW))
    varloop["text_config"]["loop_config"]["is_varloop"] = True
    with pytest.raises(ValueError, match="variable-pass"):
        Inkling2Config.from_dict(varloop)
    off_block = json.loads(json.dumps(RAW))
    off_block["text_config"]["loop_config"]["core_start"] = 3
    with pytest.raises(ValueError, match="block"):
        Inkling2Config.from_dict(off_block)


@pytest.mark.parametrize("raw", [RAW, UNLOOPED], ids=["looped", "unlooped"])
def test_steps_match_one_prefill(raw):
    """Prefill in chunks, decode token by token and two rows packed in one step all give what one prefill gives:
    the windows, the conv histories and the per-visit keys carry over steps and stay with their row."""
    config = Inkling2Config.from_dict(raw)
    model = _randomized(Inkling2TextModel(config))
    gen = torch.Generator().manual_seed(1)
    a, b = torch.randint(0, 100, (19,), generator=gen), torch.randint(0, 100, (11,), generator=gen)
    whole_a = _logits(model, DenseState(config), [{0: a}])[0][0]
    whole_b = _logits(model, DenseState(config), [{0: b}])[0][0]
    steps = [{0: a[:7], 1: b[:3]}, {1: b[3:4], 0: a[7:8]}, {0: a[8:15]}, {0: a[15:16], 1: b[4:]}, {0: a[16:]}]
    got = _logits(model, DenseState(config), steps)
    torch.testing.assert_close(torch.cat(got[0]), whole_a, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(torch.cat(got[1]), whole_b, rtol=1e-4, atol=1e-4)


def test_every_pass_changes_the_output():
    """The loop is live: zeroing a later pass's message gain moves the logits."""
    config = Inkling2Config.from_dict(RAW)
    model = _randomized(Inkling2TextModel(config))
    ids = torch.arange(12)
    before = _logits(model, DenseState(config), [{0: ids}])[0][0]
    with torch.no_grad():
        model.layers[2].controllers.mlp.gain_weight.zero_()
    after = _logits(model, DenseState(config), [{0: ids}])[0][0]
    assert (before - after).abs().max() > 1e-3


def test_nvfp4_decodes_nibbles_low_first():
    # 0x21: the even element is code 1 (0.5) and the odd one code 2 (1.0); 0xF8: -0.0 then -6.0
    codes = torch.tensor([[[0x21, 0xF8] + [0] * 6]], dtype=torch.uint8)
    # E4M3 0x38 is 1.0 and 0x40 is 2.0
    for scale_byte, block in ((0x38, 1.0), (0x40, 2.0)):
        scale = torch.tensor([[[scale_byte]]], dtype=torch.uint8)
        decoded = dequantize_nvfp4(codes, scale, torch.tensor([3.0]), dtype=torch.float32)
        assert decoded.shape == (1, 1, 16)
        assert decoded[0, 0, :4].tolist() == [0.5 * block * 3, 1.0 * block * 3, 0.0, -6.0 * block * 3]

    gen = torch.Generator().manual_seed(2)
    weight = torch.randn(3, 4, 32, generator=gen)
    packed, scale, amax, denominator = quantize_nvfp4(weight)
    assert packed.shape == (3, 4, 16) and scale.shape == (3, 4, 2)
    decoded = dequantize_nvfp4(packed, scale, amax / denominator, dtype=torch.float32)
    assert (decoded - weight).abs().max() < 0.3 * weight.abs().max()


def test_e4m3_table_matches_torch():
    byte = torch.arange(256, dtype=torch.uint8)
    ours, theirs = e4m3_table(), byte.view(torch.float8_e4m3fn).float()
    finite = ~theirs.isnan()
    assert finite.sum() == 254
    torch.testing.assert_close(ours[finite], theirs[finite], rtol=0, atol=0)
    assert ours[~finite].isnan().all()


def _write_checkpoint(tmp_path, model: Inkling2TextModel, quantized: bool):
    """``model`` as a Thinking Machines checkpoint directory: ``model.llm.*`` names, the unembedding padded, and with
    ``quantized`` the first layers' experts as NVFP4 and the last layer's as MXFP8."""
    from safetensors.torch import save_file

    config, tensors = model.config, {}
    for name, param in model.state_dict().items():
        tensor = param.detach().clone()
        if name == "unembed.weight":
            tensor = torch.cat([tensor, tensor.new_zeros(config.vocab_size - tensor.shape[0], tensor.shape[1])])
        if quantized and ".mlp.experts." in name:
            layer = int(name.split(".")[1])
            if layer < config.num_hidden_layers - 1:
                codes, scale, amax, denominator = quantize_nvfp4(tensor)
                tensors[f"model.llm.{name}_scale"] = scale.view(torch.float8_e4m3fn)
                tensors[f"model.llm.{name}_amax"] = amax
                tensors[f"model.llm.{name}_outer_scale_denominator"] = denominator
                tensor = codes
            else:
                table = e4m3_table().nan_to_num(nan=float("inf"))
                scale = torch.full((*tensor.shape[:2], tensor.shape[2] // 32), 126, dtype=torch.uint8)
                byte = ((tensor * 2)[..., None] - table).abs().argmin(dim=-1).to(torch.uint8)
                tensor = byte.view(torch.float8_e4m3fn)
                tensors[f"model.llm.{name}_scale"] = scale
        tensors[f"model.llm.{name}"] = tensor
    # two shards, so that one layer's expert tensors straddle them
    names = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, part in shards.items():
        save_file({name: tensors[name] for name in part}, str(tmp_path / shard))
    index = {"weight_map": {name: shard for shard, part in shards.items() for name in part}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))


def test_loader_reads_dense_and_quantized_checkpoints(tmp_path):
    config = Inkling2Config.from_dict(RAW)
    model = _randomized(Inkling2TextModel(config))
    ids = torch.arange(10)

    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    _write_checkpoint(dense_dir, model, quantized=False)
    loaded = Inkling2TextModel(config).eval()
    load_text_weights(loaded, dense_dir, dtype=torch.float32)
    want = _logits(model, DenseState(config), [{0: ids}])[0][0]
    torch.testing.assert_close(_logits(loaded, DenseState(config), [{0: ids}])[0][0], want, rtol=0, atol=0)

    quant_dir = tmp_path / "quant"
    quant_dir.mkdir()
    _write_checkpoint(quant_dir, model, quantized=True)
    decoded, packed = Inkling2TextModel(config).eval(), Inkling2TextModel(config).eval()
    load_text_weights(decoded, quant_dir, dtype=torch.float32)
    load_text_weights(packed, quant_dir, dtype=torch.float32, pack_experts=True)
    assert not hasattr(packed.layers[0].mlp.experts, "w13_weight")
    assert packed.layers[0].mlp.experts.packed == {"w13_weight": "nvfp4", "w2_weight": "nvfp4"}
    assert packed.layers[-1].mlp.experts.packed == {"w13_weight": "mxfp8", "w2_weight": "mxfp8"}
    # the experts are quantized, so the logits moved, and decoding at load or at use is the same model
    got = _logits(decoded, DenseState(config), [{0: ids}])[0][0]
    assert (got - want).abs().max() > 1e-3
    torch.testing.assert_close(_logits(packed, DenseState(config), [{0: ids}])[0][0], got, rtol=1e-5, atol=1e-5)

    (dense_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="sets no value"):
        load_text_weights(Inkling2TextModel(config), dense_dir, dtype=torch.float32)


def test_fp32_parameters_are_the_references():
    config = Inkling2Config.from_dict(RAW)
    names = [name for name, _ in Inkling2TextModel(config).named_parameters() if keeps_fp32(name)]
    kinds = {".".join(part for part in name.split(".") if not part.isdigit()) for name in names}
    assert kinds == {
        "attn_res.attn_queries", "attn_res.mlp_queries", "attn_res.output_query",
        "middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries",
        "layers.mlp.gate.weight", "layers.mlp.gate.bias", "layers.attn_sconv.weight", "layers.mlp_sconv.weight",
        "layers.attn.k_sconv.weight", "layers.attn.v_sconv.weight",
        *(f"layers.controllers.{gate}.{weight}" for gate in ("attn", "k", "v", "mlp")
          for weight in ("forget_weight", "gain_weight")),
    }


def test_the_declaration_resolves_one_state_layer_per_visit():
    """The loop needs nothing new of the contract's storage: 8 layers of weights declare 16 layers of state, the
    engine keeps a window of the 12 sliding visits, and each short conv gets a slot per request and visit."""
    pytest.importorskip("triton", reason="the engine's resources import it")
    from mstar.engine.state import Array, CausalConv, Entry, TensorType, Value
    from mstar.engine.state.adapters import StateSetup, _resolve
    from mstar.model.inkling2.config import ATTN_FULL, ATTN_SLIDING, CONV_STATES, KV_CACHE
    from mstar.model.inkling2.state import declared_state

    config = Inkling2Config.from_dict(RAW)
    arrays = [declared for declared in declared_state(config) if isinstance(declared, Array)]
    resolved = _resolve(arrays, StateSetup())
    specs = {spec.resource_key: spec.config for group in resolved.specs.values() for spec in group}
    assert specs[KV_CACHE].num_layers == config.num_visits == 16
    assert specs[ATTN_SLIDING].sliding_window == 6
    # the pool's layers the window keeps: every visit of a sliding layer, the later passes' included
    assert specs[ATTN_SLIDING].layers == tuple(sorted(config.sliding_visits))
    assert specs[ATTN_FULL].sliding_window is None
    for name, channels in zip(CONV_STATES, (16, 16, 32, 32), strict=True):
        assert specs[name].num_layers == 16
        assert specs[name].blocks["conv"].shape == (channels, 3)
        assert specs[name].blocks["conv"].dtype == torch.float32

    # What the forward still needs. A conv on a Value binds only beside a linear attention today, so the stack keeps
    # the conv histories as plain fields; this flips when a conv gets a resource of its own.
    alone = Value(
        "alone", nodes={"LLM"}, layers={0}, entry=Entry({"conv": TensorType((4, 3), dtype=torch.float32)}),
        updates={"conv": CausalConv(activation=None)},
    )
    with pytest.raises(ValueError, match="inside one linear attention update"):
        _resolve([alone], StateSetup())


# The reference comparison


def _reference(raw: dict):
    loop = pytest.importorskip("transformers.models.inkling2_loop", reason="needs Transformers >= 5.24")
    text = raw["text_config"]
    sliding = set(text["local_layer_ids"])
    config = loop.Inkling2LoopTextConfig(
        vocab_size=text["vocab_size"], unpadded_vocab_size=text["unpadded_vocab_size"],
        hidden_size=text["hidden_size"], num_hidden_layers=text["num_hidden_layers"],
        num_attention_heads=text["num_attention_heads"], num_key_value_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"], swa_num_attention_heads=text["swa_num_attention_heads"],
        swa_num_key_value_heads=text["swa_num_key_value_heads"], swa_head_dim=text["swa_head_dim"],
        sliding_window_size=text["sliding_window_size"], d_rel=text["d_rel"], rel_extent=text["rel_extent"],
        log_scaling_n_floor=text["log_scaling_n_floor"], log_scaling_alpha=text["log_scaling_alpha"],
        layer_types=["hybrid_sliding" if i in sliding else "hybrid" for i in range(text["num_hidden_layers"])],
        max_position_embeddings=text["model_max_length"], rms_norm_eps=text["rms_norm_eps"],
        conv_kernel_size=text["sconv_kernel_size"], moe_intermediate_size=text["intermediate_size"],
        n_routed_experts=text["n_routed_experts"], num_experts_per_tok=text["num_experts_per_tok"],
        route_scale=text["route_scale"], qk_l2_clip_threshold=text["qk_l2_clip_threshold"],
        rel_l2_clip_threshold=text["rel_l2_clip_threshold"],
        n_layers_per_attn_res_block=text["n_layers_per_attn_res_block"], mlp_gate_softcap=text["mlp_gate_softcap"],
        mlp_up_softcap=text["mlp_up_softcap"], final_logit_softcapping=text["final_logit_softcapping"],
        loop_config=text["loop_config"], pad_token_id=0, eos_token_id=99,
    )
    return loop.Inkling2LoopForCausalLM(config).eval().float()


_RENAMES = (
    ("model.embed_tokens.embed_norm.", "embed_norm."), ("model.embed_tokens.", "embed."),
    ("lm_head.", "unembed."), ("model.final_input.query", "attn_res.output_query"), ("model.", ""),
    (".self_attn.q_proj.linear.", ".attn.wq_du."), (".self_attn.q_proj.norm.", ".attn.q_l2_clip."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."), (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.k_proj.sconv.", ".attn.k_sconv."), (".self_attn.v_proj.sconv.", ".attn.v_sconv."),
    (".self_attn.relative_position_bias.linear.", ".attn.wr_du."),
    (".self_attn.relative_position_bias.norm.", ".attn.rel_l2_clip."),
    (".self_attn.relative_position_bias.proj", ".attn.rel_logits_proj.proj"),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."), (".self_attn.o_proj.gate_proj.", ".attn.gate_attn."),
    (".self_attn.sink_proj.", ".attn.attn_sink_proj."),
    (".post_attention_convolution.conv1d.", ".attn_sconv."), (".post_mlp_convolution.conv1d.", ".mlp_sconv."),
    ("sconv.conv1d.weight", "sconv.weight"), ("sconv.static_weight", "sconv.static_w"),
    ("sconv.weight_proj.weight", "sconv.weight_proj"),
    (".q_input_layernorm.", ".q_input_norm."), (".k_input_layernorm.", ".k_input_norm."),
    (".v_input_layernorm.", ".v_input_norm."), (".input_layernorm.", ".attn_norm."),
    (".post_attention_layernorm.", ".mlp_norm."),
    (".mlp.gate.e_score_correction_bias", ".mlp.gate.bias"), (".mlp.experts.down_proj", ".mlp.experts.w2_weight"),
    (".q_message_gate.", ".controllers.attn."), (".k_message_gate.", ".controllers.k."),
    (".v_message_gate.", ".controllers.v."), (".mlp_message_gate.", ".controllers.mlp."),
    (".down_proj.weight", ".down_weight"), (".forget_gate_proj.weight", ".forget_weight"),
    (".message_gate_proj.weight", ".gain_weight"),
)


def _to_checkpoint_names(reference_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The reference's state dict under the checkpoint's names and layouts: Transformers' conversion, backwards."""
    out = {}
    for name, tensor in reference_state.items():
        for old, new in _RENAMES:
            name = name.replace(old, new)
        parts = name.split(".")
        if name == "message_input.query":
            out["middle_cycle_cross_pass_queries"] = tensor[:, [0, 3]].flatten(0, 1)
            out["middle_cycle_cross_pass_kv_queries"] = tensor[:, 1:3].flatten(0, 1)
        elif name.endswith(".attention_input.query"):
            out[f"attn_res.attn_queries.{int(parts[1]) - 1}"] = tensor
        elif name.endswith(".mlp_input.query"):
            out[f"attn_res.mlp_queries.{parts[1]}"] = tensor
        elif name.endswith(".mlp.experts.gate_up_proj"):
            # gate rows then up rows, to the checkpoint's interleaved rows
            gate, up = tensor.chunk(2, dim=1)
            out[name.replace("gate_up_proj", "w13_weight")] = torch.stack([gate, up], dim=2).flatten(1, 2)
        else:
            out[name] = tensor
    return out


@pytest.fixture(scope="module")
def pair():
    reference = _reference(RAW)
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, tensor in [*reference.named_parameters(), *reference.named_buffers()]:
            if name.endswith(("norm.weight", "norm.scale")):
                tensor.copy_(1.0 + 0.2 * torch.randn(tensor.shape, generator=gen))
            else:
                tensor.copy_(0.3 * torch.randn(tensor.shape, generator=gen))
    config = Inkling2Config.from_dict(RAW)
    model = Inkling2TextModel(config).eval()
    missing, unexpected = model.load_state_dict(_to_checkpoint_names(reference.state_dict()), strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return reference, model, config


def test_prefill_matches_the_reference(pair):
    reference, model, config = pair
    ids = torch.randint(0, 100, (23,), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        want = reference(input_ids=ids[None]).logits[0]
    got = _logits(model, DenseState(config), [{0: ids}])[0][0]
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    assert (got.argmax(-1) == want.argmax(-1)).all()


def test_cached_decode_matches_the_reference(pair):
    """The reference decoding through its own cache, one layer of cache per visit, against ours step by step."""
    reference, model, config = pair
    ids = torch.randint(0, 100, (21,), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        out = reference(input_ids=ids[None, :9], use_cache=True)
        want = [out.logits[0]]
        for i in range(9, len(ids)):
            out = reference(input_ids=ids[None, i:i + 1], cache=out.cache, use_cache=True)
            want.append(out.logits[0])
    assert len(out.cache.layers) == config.num_visits
    steps = [{0: ids[:9]}, *({0: ids[i:i + 1]} for i in range(9, len(ids)))]
    got = _logits(model, DenseState(config), steps)[0]
    torch.testing.assert_close(torch.cat(got), torch.cat(want), rtol=1e-4, atol=1e-4)


def test_nvfp4_and_mxfp8_decode_as_the_reference_decodes():
    ops = pytest.importorskip("transformers.core_model_loading")
    gen = torch.Generator().manual_seed(6)
    codes, scale, amax, denominator = quantize_nvfp4(torch.randn(9, 4, 32, generator=gen))
    sources = ["w", "w_scale", "w_amax", "w_denominator"]
    op = ops.Inkling2LoopDequantizeExperts()
    want = op.convert(
        {"w": codes, "w_scale": scale.view(torch.float8_e4m3fn), "w_amax": amax, "w_denominator": denominator},
        sources, ["out"],
    )["out"]
    got = dequantize_nvfp4(codes, scale, amax / denominator, dtype=torch.bfloat16)
    torch.testing.assert_close(got, want, rtol=0, atol=0)

    byte = torch.randint(0, 256, (9, 4, 64), generator=gen, dtype=torch.uint8)
    byte[(byte & 0x7F) == 0x7F] = 0
    mx_scale = torch.randint(120, 130, (9, 4, 2), generator=gen, dtype=torch.uint8)
    want = op.convert({"w": byte.view(torch.float8_e4m3fn), "w_scale": mx_scale}, sources, ["out"])["out"]
    got = dequantize_mxfp8(byte.view(torch.float8_e4m3fn), mx_scale, dtype=torch.bfloat16)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
