"""GLM-5.4's model class, declarations and text modules on CPU, with no reference: what a deployment may set, what each
prompt lays out, which parameters stay fp32, and that a forward leaves no picks behind."""
from __future__ import annotations

import gc
import json
import sys
import types
import weakref

import pytest
import torch
import torch.nn.functional as F

from mstar.engine import accelerator_graph_runner
from mstar.engine.resources.dsa.sparse_mla import MAX_ROWS
from mstar.engine.resources.kv import manager as kv_mod
from mstar.engine.state import Selected, Window
from mstar.engine.state.analysis import state_declaration_problems
from mstar.model.components.glm_media import VISION, VISION_WALK
from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM
from mstar.model.glm_loop.components.language_model import GlmLoopLanguageModel
from mstar.model.glm_loop.config import (
    INDEX_KEYS,
    KV,
    KV_LOOP_SWA,
    MTP_SEED,
    PROMPT_LEN,
    SAMPLER,
    GlmLoopModelConfig,
)
from mstar.model.glm_loop.glm_loop_model import GlmLoopModel
from mstar.model.glm_loop.submodules import GlmLoopLLMSubmodule
from mstar.model.glm_loop.tests.testing import LoopEngine
from mstar.model.multimodal import MEDIA_EMBEDS, MEDIA_MASK, MediaPads
from mstar.model.multimodal_decoder import MediaPrompt
from mstar.model.submodule_base import ARNodeInputs, InputMetadata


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


def _model(**kwargs) -> GlmLoopModel:
    return GlmLoopModel("", tokenizer_mode="byte", **kwargs)


# -- the schedule and the state -------------------------------------------------------------------

def test_the_schedule_runs_78_layers_as_106():
    config = GlmLoopModelConfig()
    steps = list(config.schedule)
    assert len(steps) == 106 and {step.layer for step in steps} == set(range(78))
    assert [step.layer for step in steps if step.cycle] == list(range(26, 54))
    assert steps[26:54] == [(i, 0) for i in range(26, 54)] and steps[54:82] == [(i, 1) for i in range(26, 54)]
    assert sorted(config.index_layer_ids) == [0, 1, 2, *range(6, 78, 4)] and len(config.index_layer_ids) == 21


def test_the_declared_state():
    """KV's 78 layers, a key a token on the 21 indexers' layers, and the second pass's window on the 28 loop layers."""
    model = _model()
    state = {declared.name: declared for declared in model.declare_state()}
    assert state[KV].layers == frozenset(range(78)) and len(state[INDEX_KEYS].layers) == 21
    assert state[KV_LOOP_SWA].layers == frozenset(range(26, 54))
    (first,), (second,) = state[KV].reads.values(), state[KV_LOOP_SWA].reads.values()
    assert first.mask == Selected(of=INDEX_KEYS) and second.mask == Window(128)
    assert first.op == second.op and first.op.scale == 256 ** -0.5
    # a hit would skip tokens whose second-pass latents the window pool has let go of
    assert all(label.keys is None for labels in model.kv_labels().values() for label in labels.values())
    assert state_declaration_problems(model) == []
    assert state_declaration_problems(_model(config_variant="reduced", vision=True)) == []


@pytest.mark.parametrize("k", [1, 3])
def test_the_declared_state_under_mtp(k):
    """The MTP layer's latents and index keys are one more layer of each, every pool takes a block of k + 1 entries a
    step, the sampler verifies k drafts, and each request the KV pool holds has a seed."""
    model = _model(mtp_num_draft_tokens=k)
    state = {declared.name: declared for declared in model.declare_state()}
    assert state[KV].layers == frozenset(range(79)) and state[INDEX_KEYS].layers - frozenset(range(78)) == {78}
    assert state[KV_LOOP_SWA].layers == frozenset(range(26, 54)), "the MTP layer runs outside the loop"
    assert {state[pool].verify_span for pool in (KV, INDEX_KEYS, KV_LOOP_SWA)} == {k + 1}
    assert state[SAMPLER].verify == k and not state[SAMPLER].penalty
    assert set(state[MTP_SEED].entry.tensors) == {"hidden", "draft"}
    assert model.kernel_settings()[MTP_SEED] == {"max_slots_of": KV}
    assert state_declaration_problems(model) == []
    assert state_declaration_problems(_model(config_variant="reduced", vision=True, mtp_num_draft_tokens=k)) == []
    plain = {declared.name: declared for declared in _model().declare_state()}
    assert MTP_SEED not in plain and plain[SAMPLER].penalty and plain[KV].verify_span == 1


@pytest.mark.parametrize("change", [
    {"loop_coda_layers": 3}, {"loop_layers": 6, "loop_coda_layers": 0}, {"loop_cycles": 3},
    {"mrope_section": (1, 3, 3)}, {"index_head_dim": 24},
    {"mla_absorb": False}, {"dsa_long_context": False}, {"index_skip_topk_offset": 0},
])
def test_a_config_the_forward_does_not_serve_is_refused(change):
    with pytest.raises(ValueError):
        GlmLoopModelConfig.reduced(**change)


@pytest.mark.parametrize("kwargs, message", [
    ({"mtp_num_draft_tokens": -1}, "0 \\(off\\) or more"), ({"mtp_num_draft_tokens": True}, "0 \\(off\\) or more"),
    ({"mtp_num_draft_tokens": 3, "max_seq_len": 8}, "no room for a prompt"), ({"dsa_long_context": False}, "always"),
    ({"max_seq_len": 2}, "max_seq_len"), ({"max_seq_len": 1 << 21}, "max_seq_len"), ({"max_seq_len": True}, "max_seq"),
    ({"kernels": "fast"}, "kernels"), ({"graph_compile": "false"}, "graph_compile"), ({"vision": "yes"}, "vision"),
    ({"config_variant": "tiny"}, "config_variant"), ({"max_image_tokens": 4}, "max_image_tokens"),
])
def test_a_deployment_kwarg_the_model_cannot_serve_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _model(**kwargs)


def test_a_checkpoints_config_sets_the_geometry(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm_loop", "text_config": {}}))
    with pytest.raises(ValueError, match="config.json lacks"):
        GlmLoopModel(str(tmp_path))


# -- prompts --------------------------------------------------------------------------------------

def test_a_text_prompt_lays_out_both_pools():
    model = _model(config_variant="reduced")
    out = model.process_prompt("hello", ["text"], ["text"])
    layout = out.metadata["state_layout"]
    for pool in (KV, KV_LOOP_SWA):
        (span,) = layout[pool]["main"].spans
        assert (span.walk, span.length, span.advance) == ("prefill", 5, 5)
        assert layout[pool]["main"].growth == (("decode_loop", 1),)
    limit = model.prompt_limit()
    model.process_prompt("a" * limit, ["text"], ["text"])
    with pytest.raises(ValueError, match=f"at most {limit}"):
        model.process_prompt("a" * (limit + 1), ["text"], ["text"])


def test_a_prompt_under_mtp_leaves_two_blocks_of_the_window_free():
    """Each verify step writes its whole block, and the next may be built when a stop lands. A max_tokens past that room
    is refused, and a request that names none gets it."""
    model = _model(config_variant="reduced", mtp_num_draft_tokens=3)
    window = model.config.max_seq_len
    assert model.prompt_limit() == window - 8
    out = model.process_prompt("hello", ["text"], ["text"], max_output_tokens=window - 12)
    assert set(out.metadata["state_layout"]) == {KV, KV_LOOP_SWA, MTP_SEED}
    with pytest.raises(ValueError, match=f"at most {window - 12} tokens"):
        model.process_prompt("hello", ["text"], ["text"], max_output_tokens=window - 11)
    assert model.get_max_output_tokens(**{PROMPT_LEN: 5}) == window - 12
    assert _model(config_variant="reduced").get_max_output_tokens(**{PROMPT_LEN: 5}) == window


def test_a_checkpoint_with_no_mtp_layer_drafts_nothing(tmp_path):
    model = _model()
    model.config.num_nextn_predict_layers = 0
    with pytest.raises(ValueError, match="one MTP layer, and it has 0"):
        model._read_serving_kwargs({"mtp_num_draft_tokens": 1})


def test_a_media_prompt_moves_the_position_by_its_grid_and_the_window_by_its_tokens():
    """An 8x12 patch image is 24 tokens and 6 positions: KV counts the positions, the window pool the entries."""
    model = _model(config_variant="reduced", vision=True)
    ids = torch.tensor([1, 2, 241, *[240] * 24, 242, 3])
    pads = MediaPads(ids=ids, offset=[3], tokens=[24], output=["vision_embeds"], grid=[(1, 8, 12)])
    out = model._media_prompt_output(MediaPrompt(pads, {}), None)
    assert out.metadata[PROMPT_LEN] == 29
    kv, window = (out.metadata["state_layout"][pool]["main"].spans for pool in (KV, KV_LOOP_SWA))
    assert [(s.kind, s.walk, s.length, s.advance, s.opens_step) for s in kv] == [
        ("ids", VISION_WALK, 3, 3, True), ("rows", VISION_WALK, 24, 6, False), ("ids", VISION_WALK, 2, 2, False)]
    assert [s.advance for s in window] == [s.length for s in window] == [3, 24, 2]


# -- the modules ----------------------------------------------------------------------------------

def _language_model(**overrides) -> GlmLoopForCausalLM:
    torch.manual_seed(0)
    lm = GlmLoopForCausalLM(GlmLoopModelConfig.reduced(**overrides))
    with torch.no_grad():
        for param in lm.parameters():
            if param.dim() > 1:
                torch.nn.init.normal_(param, std=param.shape[-1] ** -0.5)
    return lm


def test_the_indexers_norm_and_matrix_and_the_rope_tables_stay_fp32_through_a_cast():
    lm = _language_model()
    indexer = lm.model.layers[0].self_attn.indexer
    norm, matrix = indexer.k_norm, indexer.hadamard.clone()
    with torch.no_grad():
        # a value bf16 can't hold
        norm.weight.fill_(1 + 2 ** -12)
    freqs, axes = lm.model.rotary_emb.inv_freq.clone(), lm.model.rotary_emb.axes.clone()
    lm = lm.to(torch.bfloat16)
    assert norm.weight.dtype == norm.bias.dtype == torch.float32
    assert (norm.weight == 1 + 2 ** -12).all(), "the weight was rounded on the way"
    assert torch.equal(lm.model.rotary_emb.inv_freq, freqs) and torch.equal(lm.model.rotary_emb.axes, axes)
    assert indexer.hadamard.dtype == torch.float32 and torch.equal(indexer.hadamard, matrix)
    assert norm(torch.ones(2, norm.normalized_shape[0], dtype=torch.bfloat16)).dtype == torch.bfloat16
    assert lm.model.layers[0].self_attn.q_b_proj.weight.dtype == torch.bfloat16


def test_a_meta_build_gets_its_rope_tables_and_hadamard_matrix_when_it_lands():
    config = GlmLoopModelConfig.reduced()
    with torch.device("meta"):
        stack = GlmLoopLanguageModel(config)
    stack = stack.to(torch.bfloat16).to_empty(device="cpu")
    want = GlmLoopLanguageModel(config)
    for name in ("inv_freq", "axes"):
        assert torch.equal(getattr(stack.rotary_emb, name), getattr(want.rotary_emb, name))
    assert torch.equal(stack.layers[0].self_attn.indexer.hadamard, want.layers[0].self_attn.indexer.hadamard)


def test_the_damp_gates_norm_takes_fp32s_epsilon():
    """On an input as small as the epsilon the gate tells `F.rms_norm`'s own from the layers' 1e-5."""
    lm = _language_model()
    hidden = 1e-3 * torch.randn(4, 128)

    def gate(eps: float) -> torch.Tensor:
        normed = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
        return torch.sigmoid(F.linear(normed, lm.model.loop_damp_gates[0].weight, lm.model.loop_damp_gates[0].bias))

    got = lm.model.damp(0, hidden)
    assert got.shape == (4, 1)
    torch.testing.assert_close(got, gate(torch.finfo(torch.float32).eps))
    assert (got - gate(1e-5)).abs().max() > 1e-2


def test_no_pick_outlives_the_forward_that_made_it():
    """A pick is [rows, index_topk] on the device. The loop's second pass takes its layers' picks and lets them go, and
    the stack clears the chain."""
    config = GlmLoopModelConfig.reduced()
    engine = LoopEngine(config, None, lm=_language_model())
    picks = []
    for layer in engine.lm.model.layers:
        attention = layer.self_attn
        index_pass = attention._index_pass

        def recording(*args, index_pass=index_pass):
            out = index_pass(*args)
            cycle = args[-1]
            if not cycle:
                picks.append(weakref.ref(out))
            return out

        attention._index_pass = recording
    engine.prefill({1: torch.arange(1, 121)})
    gc.collect()
    assert len(picks) == config.num_hidden_layers and all(ref() is None for ref in picks)
    assert engine.lm.model._chain.picks is None
    assert all(layer.self_attn._first_picks is None for layer in engine.lm.model.layers)


# -- the node -------------------------------------------------------------------------------------

@pytest.mark.parametrize("k", [0, 2])
def test_the_node_captures_decode_text_prefill_whole_and_in_parts_and_mixed_without_mtp(k):
    config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=k, max_seq_len=8192)
    node = GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=k), config)
    captures = {each.capture_graph_walk: each for each in node.get_accelerator_graph_configs(torch.device("cpu"))}
    assert set(captures) == {"decode", "prefill", "chunk"} | (set() if k else {"mixed"})
    # a scheduled prompt step, of whole prompts or parts of them, has one key's captures to replay
    whole, part = captures["prefill"], captures["chunk"]
    assert whole.replay_graph_walks == ["prefill"] and part.replay_graph_walks == ["chunk", "prefill"]
    assert (whole.additional_key_info, part.additional_key_info) == (None, "chunk")
    # each replays the longest step the node's policy schedules
    longest = _model(mtp_num_draft_tokens=k).chunking_policy_of()["LLM", "prefill"].max_batch_tokens
    assert longest == (node.MTP_PROMPT_TOKENS if k else node.MAX_MIXED_TOKENS)
    assert max(part.get_total_tokens(1)) == max(whole.get_total_tokens(1)) == longest
    fp8 = GlmLoopModelConfig.reduced_fp8()
    assert GlmLoopLLMSubmodule(GlmLoopForCausalLM(fp8), fp8).get_accelerator_graph_configs(torch.device("cpu")) == [], (
        "the reference MoE dispatch reads the host, which a capture can't")


@pytest.mark.parametrize("k, budget, ladders, want", [
    (0, None, {"prefill": [64, 512]}, {"prefill": [64, 512], "chunk": [128, 256, 512, 1024, 2048]}),
    (0, None, {"chunk": [256, 2048]}, {"prefill": [32, 64, 128, 256, 512, 1024, 2048], "chunk": [256, 2048]}),
    (0, None, {"prefill": [64, 512], "chunk": [256, 2048, 4096], "mixed": [512, 2048]},
     {"prefill": [64, 512], "chunk": [256, 2048], "mixed": [512, 2048]}),
    (1, 8192, {"prefill": [2048, 8192], "chunk": {1: [2048, 8192], 4: [8192]}},
     {"prefill": [2048, 8192], "chunk": [2048, 8192]}),
], ids=["whole prompts", "parts", "both and mixed, past the budget", "MTP with a larger budget"])
def test_a_serving_config_sets_the_captured_lengths_of_whole_prompts_and_of_parts(k, budget, ladders, want):
    """Through the config's checks at load and what applies it to the captures, which drops a length past any step's."""
    from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner
    from mstar.engine.chunking import ChunkingManagement
    from mstar.worker.engine_manager import _prefill_token_buckets, _split_token_ladders

    config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=k, max_seq_len=16384)
    node, model = GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=k), config), _model(mtp_num_draft_tokens=k)
    serving = {"prefill_token_buckets": {"LLM": ladders}}
    if budget:
        serving["max_batch_tokens"] = {"LLM": {"prefill": budget}}
    walks, regions = _split_token_ladders(_prefill_token_buckets(serving), model)
    assert (walks, regions) == (serving["prefill_token_buckets"], {})
    chunking = ChunkingManagement({"LLM": node})
    chunking.configure(model, serving)
    runner = AcceleratorGraphRunner(
        submodule_name="LLM", submodule=node, resources={}, step_runner=None, device=torch.device("cpu"),
        autocast_dtype=None, joint_comm_group=types.SimpleNamespace(world_size=1), num_slots=1, head_shards=1,
        token_ladders=walks["LLM"], step_tokens=lambda walk, rows: chunking.max_step_tokens("LLM", walk, rows))
    captured = {}
    for spec in runner._get_slot_specs():
        if spec.bucket.bs == (4 if spec.bucket.graph_walk == "mixed" else 1):
            captured.setdefault(spec.bucket.graph_walk, []).append(spec.bucket.num_tokens)
    assert {walk: sorted(captured[walk]) for walk in want} == want


def test_a_ladder_for_a_capture_the_node_does_not_name_is_still_refused():
    from mstar.worker.engine_manager import _split_token_ladders

    assert _split_token_ladders({"LLM": {"chunks": [64]}}, _model()) == ({}, {"LLM": {"chunks": [64]}}), (
        "left for the piecewise regions, which refuse a name that is none of theirs")
    with pytest.raises(ValueError, match="which it does not run"):
        _split_token_ladders({"vision_encoder": {"chunk": [64]}}, _model(config_variant="reduced", vision=True))


@pytest.mark.parametrize("asked, sizes", [(None, [1, 2, 4]), ([1], [1]), ([2, 16], [2]), ([8], [])])
def test_a_vision_node_captures_media_prefill_at_the_deployments_batch_sizes(asked, sizes):
    config = GlmLoopModelConfig.reduced(prefill_capture_batch_sizes=asked, max_seq_len=2048)
    node = GlmLoopLLMSubmodule(_language_model(), config, media=VISION)
    captures = {each.capture_graph_walk: each for each in node.get_accelerator_graph_configs(torch.device("cpu"))}
    media = captures[VISION_WALK]
    assert media.replay_graph_walks == [VISION_WALK]
    assert media.compile and media.compile_mode is None and media.capture_batch_sizes == sizes
    # one row holds at most the window
    assert media.get_total_tokens(1) == [64, 128, 256, 512, 1024, 2048] and media.get_total_tokens(4)[-1] == 4096
    row, padding = media.get_node_inputs(1, 64) + media.get_node_inputs(1, 0)
    assert row.tensor_inputs[MEDIA_EMBEDS].shape == (64, config.hidden_size)
    assert row.tensor_inputs[MEDIA_MASK].shape == (64,)
    assert row.custom_pos_ids.shape == (3, 64) and row.custom_pos_ids.dtype == torch.float32
    assert padding.input_seq_len == padding.resource_step_info == 0 and padding.custom_pos_ids.shape == (3, 0)


@pytest.mark.parametrize("k", [0, 1])
def test_the_captures_compile_at_the_deployments_level(monkeypatch, k):
    """``mstar serve -O``: a mode of the config's own would opt the capture out of it."""
    def captures(**overrides):
        config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=k, **overrides)
        return GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=k), config).get_accelerator_graph_configs(
            torch.device("cpu"))

    for each in captures():
        assert each.compile and each.compile_mode is None, each.capture_graph_walk
        for level, own in accelerator_graph_runner.COMPILE_LEVELS.items():
            monkeypatch.setattr(accelerator_graph_runner, "compile_level", lambda level=level: level)
            kwargs = accelerator_graph_runner.compile_kwargs(each.compile_mode, each.inductor_options)
            assert kwargs == {"fullgraph": False, "dynamic": False, **own}
    assert not any(each.compile for each in captures(graph_compile=False))


@pytest.mark.parametrize("k, largest", [(1, 64), (127, 64), (128, 48), (1023, 8), (4094, 2), (8191, 1), (8192, None)])
def test_a_verify_steps_captures_fit_one_sparse_plan(k, largest):
    """The DSA and window resources refuse a bucket past `MAX_ROWS` rows, which fails the node's start. No bucket at all
    leaves decode eager."""
    node = GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=k), GlmLoopModelConfig.reduced(
        mtp_num_draft_tokens=k))
    decode = node.get_accelerator_graph_configs(torch.device("cpu"))[0]
    sizes = decode.capture_batch_sizes
    assert sizes == [n for n in node.MTP_CAPTURE_BATCH_SIZES if largest and n <= largest]
    assert all(tokens <= MAX_ROWS for n in sizes for tokens in decode.get_total_tokens(n))


def test_a_verify_step_verifies_every_pool_and_its_capture_holds_the_block():
    node = GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=3), GlmLoopModelConfig.reduced(
        mtp_num_draft_tokens=3))
    decode, prefill, _ = node.get_accelerator_graph_configs(torch.device("cpu"))
    assert decode.capture_graph_walk == "decode" and decode.single_request_inputs.input_seq_len == 4
    assert decode.capture_batch_sizes == node.MTP_CAPTURE_BATCH_SIZES
    assert max(max(lengths) for lengths in prefill.capture_token_lengths.values()) == node.MTP_PROMPT_TOKENS
    row = ARNodeInputs(input_ids=torch.ones(1, dtype=torch.long), input_seq_len=4)
    step = node.declare_step("decode", [1, 2], [row, row])
    assert [segment.span for segment in step.segments] == [4, 4]
    assert {name for name, each in step.state.items() if getattr(each, "verify", False)} == {
        KV, INDEX_KEYS, KV_LOOP_SWA}
    assert set(step.state) == {KV, INDEX_KEYS, KV_LOOP_SWA, MTP_SEED, SAMPLER}
    # the engine's token cut ends a run
    assert node.token_stop.verify_walk == "decode" and not node.token_stop.runtime_check


def test_a_verify_step_is_scheduled_ahead_of_the_last_ones_counts():
    """Its rows read their anchor off the sampler, and their places off the pools' resident tables. Where those refuse,
    its admit waits for the counts (`Engine._plan_verify_ahead`)."""
    node = GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=1), GlmLoopModelConfig.reduced(
        mtp_num_draft_tokens=1))
    assert node.device_loopback.covers("decode") and node.resident_walks() == {"decode"}
    assert node.verify_ahead_optional and node.verify_ahead_waits
    assert node.get_input_sequence_len("decode", None, {}).seq_len == 2
    assert node.step_is_input_free("decode")
    for k in (0, 1):
        decode = _model(config_variant="reduced", mtp_num_draft_tokens=k).get_graph_walk_graphs()["decode"]
        assert decode.get_nodes()["LLM"].enable_async_scheduling


def test_a_chunk_short_of_its_prompt_has_captures_of_its_own_under_mtp():
    """It pairs its last row with the next chunk's first token, an input a whole prompt's capture doesn't hold. A media
    prompt's has none that does, and runs eager."""
    ids = torch.arange(4)
    whole = ARNodeInputs(input_ids=ids, input_seq_len=4)
    for k, want in ((0, {"prefill": None, VISION_WALK: None}), (2, {"prefill": "chunk", VISION_WALK: "eager"})):
        node = GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=k), GlmLoopModelConfig.reduced(
            mtp_num_draft_tokens=k))
        first = node.split_inputs("prefill", None, whole, 0, 3)
        first.chunk_total = 4    # as the engine marks a cut row
        assert {name: value.tolist() for name, value in first.kwargs.items()} == ({"mtp_next": [3]} if k else {})
        assert node.split_inputs("prefill", None, whole, 3, 4).kwargs == {}
        assert node.declare_step("prefill", [1, 2], [first, whole]).cg_key_info == want["prefill"]
        assert node.declare_step("prefill", [2], [whole]).cg_key_info is None
        rows = {1: InputMetadata(is_final_chunk=False), 2: InputMetadata()}
        for walk in ("prefill", VISION_WALK):
            assert node.cg_key_info(walk, {}, rows) == want[walk]
            assert node.cg_key_info(walk, {}, {2: rows[2]}) is None
            assert node.declare_step(walk, [1, 2], [first, whole]).cg_key_info == want[walk]
        assert node.cg_key_info("decode", {}, rows) is None


def test_a_media_steps_next_positions_skip_a_replays_padding_rows():
    """Each prompt's last token is followed by the one its step samples, a position past the prompt. A padding row has
    no token, and a column for it would run past a full bucket."""
    node = GlmLoopLLMSubmodule(_language_model(mtp_num_draft_tokens=1), GlmLoopModelConfig.reduced(
        mtp_num_draft_tokens=1), media=VISION)
    node.next_position = {1: 0, 2: 100}.get
    rows = [ARNodeInputs(input_seq_len=3, resource_step_info=2), ARNodeInputs(input_seq_len=2, resource_step_info=2),
            ARNodeInputs(input_seq_len=0, resource_step_info=0)]
    ids = torch.tensor([[0., 0, 1, 100, 101], [0, 1, 1, 100, 101], [0, 0, 1, 100, 101]])
    after = node._next_positions(types.SimpleNamespace(request_ids=[1, 2, -1]), rows, ids)
    assert after.tolist() == [[0, 1, 2, 101, 102], [1, 1, 2, 101, 102], [0, 1, 2, 101, 102]]


def test_a_chunk_before_a_prompts_last_keeps_no_sample():
    node = GlmLoopLLMSubmodule(_language_model(), GlmLoopModelConfig.reduced())
    ids = torch.ones(4, dtype=torch.long)
    rows = [node.split_inputs("prefill", None, ARNodeInputs(input_ids=ids, input_seq_len=4), 0, 2),
            ARNodeInputs(input_ids=ids, input_seq_len=4)]
    rows[0].chunk_total = 4    # as the engine marks a cut row
    assert [row.is_final_chunk for row in rows] == [False, True]
    step = node.declare_step("prefill", [1, 2], rows)
    assert step.state["sampler"].kept_rows == frozenset({2})
    assert set(step.state) == {KV, INDEX_KEYS, KV_LOOP_SWA, "sampler"}
