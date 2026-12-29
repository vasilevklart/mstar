"""GLM-5.4's mixed steps on CPU, decode rows beside chunks of prompts, on random weights through the real engine: the KV
pool and the loop's window pool with their pages, the DSA resource and the window's plan.

Every query row reads its own prefix, so a row's hidden state is the one its own walk's step gives it. The dense and the
picking reads sum the same keys in another order, and which one an eager step runs goes by its longest row. So a row is
held to its own step bit for bit where both steps read alike, and to fp32's rounding where they don't."""
from __future__ import annotations

import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mstar.engine.accelerator_graph_config import decode_rows_then_prompt
from mstar.engine.resources.dsa.prefill import PREFILL_CHUNK_TOKENS
from mstar.engine.resources.kv import manager as kv_mod
from mstar.model.components.glm_media import VISION_WALK
from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM
from mstar.model.glm_loop.config import KV_LOOP_SWA, SAMPLER, GlmLoopModelConfig
from mstar.model.glm_loop.glm_loop_model import GlmLoopModel
from mstar.model.glm_loop.submodules import GlmLoopLLMSubmodule
from mstar.model.glm_loop.tests.testing import LoopEngine, Media, Row
from mstar.model.keys import MIXED
from mstar.model.submodule_base import ARNodeInputs, InputMetadata


class _RowsAlone(TorchDispatchMode):
    """Runs a row at a time the CPU operators whose rounding of a row depends on how many rows there are, which a mixed
    step changes: a BLAS picks its kernel by the row count, and sigmoid and silu end an array in another routine."""

    # each operator's argument that holds the rows, and their dim in it
    ROWS = {torch.ops.aten.mm.default: (0, 0), torch.ops.aten.addmm.default: (1, 0), torch.ops.aten.bmm.default: (0, 1),
            torch.ops.aten.sigmoid.default: (0, 0), torch.ops.aten.silu.default: (0, 0)}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in self.ROWS:
            return func(*args, **(kwargs or {}))
        at, dim = self.ROWS[func]
        return torch.cat([func(*args[:at], row, *args[at + 1:]) for row in args[at].split(1, dim=dim)], dim=dim)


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
    monkeypatch.setattr(kv_mod, "_DEBUG_ASSERTS", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _language_model(config: GlmLoopModelConfig) -> GlmLoopForCausalLM:
    torch.manual_seed(0)
    lm = GlmLoopForCausalLM(config)
    with torch.no_grad():
        for param in lm.parameters():
            if param.dim() > 1:
                torch.nn.init.normal_(param, std=param.shape[-1] ** -0.5)
    return lm


def _ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(seed))


# -- what the model declares ----------------------------------------------------------------------

def _model(**kwargs) -> GlmLoopModel:
    return GlmLoopModel("", tokenizer_mode="byte", **kwargs)


def test_text_prefill_and_decode_share_the_mixed_walk_without_mtp():
    assert _model().combined_walk_of() == {("LLM", "prefill"): MIXED, ("LLM", "decode"): MIXED}
    # a media prompt brings its own positions and rows, and keeps its own steps
    vision = _model(config_variant="reduced", vision=True)
    assert ("LLM", VISION_WALK) not in vision.combined_walk_of()
    # a verify step's rows are blocks
    assert _model(mtp_num_draft_tokens=2).combined_walk_of() == {}


def test_a_mixed_step_has_a_budget_its_captures_hold():
    budget = GlmLoopLLMSubmodule.MAX_MIXED_TOKENS
    policies = _model(config_variant="reduced", vision=True).chunking_policy_of()
    assert policies["LLM", "prefill"].chunkable and policies["LLM", "prefill"].max_batch_tokens == budget
    assert not policies["LLM", MIXED].chunkable and policies["LLM", MIXED].max_batch_tokens == budget
    assert policies["LLM", VISION_WALK].chunkable
    assert policies["LLM", VISION_WALK].max_batch_tokens == PREFILL_CHUNK_TOKENS
    # a verify step waits for the chunk before it, and a prompt for the verify steps between its own
    drafting = _model(mtp_num_draft_tokens=2).chunking_policy_of()
    assert set(drafting) == {("LLM", "prefill")}
    assert drafting["LLM", "prefill"].chunkable
    assert drafting["LLM", "prefill"].max_batch_tokens == GlmLoopLLMSubmodule.MTP_PROMPT_TOKENS


def _mixed_config(**overrides):
    config = GlmLoopModelConfig.reduced(**overrides)
    node = GlmLoopLLMSubmodule(_language_model(config), config)
    return {each.capture_graph_walk: each for each in node.get_accelerator_graph_configs(torch.device("cpu"))}


def test_the_mixed_capture_is_one_token_rows_and_a_prompt():
    mixed = _mixed_config(max_seq_len=4096)[MIXED]
    assert mixed.token_layout is decode_rows_then_prompt
    assert [row.input_seq_len for row in mixed.get_node_inputs(4, 256)] == [1, 1, 1, 253]
    assert max(mixed.get_total_tokens(4)) == GlmLoopLLMSubmodule.MAX_MIXED_TOKENS
    # a bucket whose prompt row would pass the serving window is left out
    assert _mixed_config(max_seq_len=512)[MIXED].get_total_tokens(4) == [128, 256, 512]
    assert _mixed_config(max_seq_len=512)[MIXED].get_total_tokens(128) == [128, 256, 512]
    assert MIXED not in _mixed_config(mtp_num_draft_tokens=2)


def test_a_mixed_step_counts_prompts_and_keeps_only_samples_something_takes():
    config = GlmLoopModelConfig.reduced()
    node = GlmLoopLLMSubmodule(_language_model(config), config)
    rows = [ARNodeInputs(input_ids=torch.tensor([9]), input_seq_len=1, graph_walk="decode"),
            ARNodeInputs(input_ids=torch.arange(4), input_seq_len=4, graph_walk="prefill", chunk_total=8),
            ARNodeInputs(input_ids=torch.arange(3), input_seq_len=3, graph_walk="prefill", chunk_start=5,
                         chunk_total=8)]
    step = node.declare_step(MIXED, [1, 2, 3], rows)
    assert [segment.span for segment in step.segments] == [1, 4, 3]
    assert set(step.state[SAMPLER].prompt_tokens) == {2, 3}
    assert step.state[SAMPLER].kept_rows == frozenset({1, 3})


@pytest.mark.parametrize("k", [0, 2])
def test_a_step_with_part_of_a_prompt_replays_the_captures_that_take_one(k):
    """What the lease reads off the engine's metadata is what the step declares, for each kind of row."""
    config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=k)
    node = GlmLoopLLMSubmodule(_language_model(config), config)
    whole, first, last = (
        ARNodeInputs(input_ids=torch.arange(4), input_seq_len=4, graph_walk="prefill", chunk_start=start,
                     chunk_total=total) for start, total in ((0, None), (0, 8), (4, 8)))
    # without MTP a prompt's first part reads no other's keys, and nothing pairs with its last token
    for rows, key in (([whole], None), ([first], "chunk" if k else None), ([last], "chunk"), ([whole, last], "chunk")):
        metadata = {rid: InputMetadata(chunk_start=row.chunk_start, is_final_chunk=row.is_final_chunk)
                    for rid, row in enumerate(rows)}
        assert node.cg_key_info("prefill", {}, per_request_input_metadata=metadata) == key
        assert node.declare_step("prefill", list(metadata), rows).cg_key_info == key
    assert node.declare_step("chunk", [1], [whole]).cg_key_info == "chunk"


@pytest.mark.parametrize("k, start", [(0, 40), (3, 0)], ids=["a later part", "a first part under MTP"])
def test_a_part_of_a_prompt_that_fails_leaves_the_key_of_the_whole_one_beside_it(k, start):
    """The slot is leased on the key the rows' metadata gives, and the engine refuses a step that declares another."""
    config = GlmLoopModelConfig.reduced(mtp_num_draft_tokens=k)
    engine = LoopEngine(config, None, lm=_language_model(config))
    cut, whole = _ids(90, seed=1), _ids(20, seed=2)
    for rid, ids in ((1, cut), (2, whole)):
        engine.rows[rid] = Row()
        engine.engine.add_request(rid, engine._request(ids, None))
    if start:
        engine._run("prefill", {1: cut}, {1: (0, start)}, chunked=True)
    split = engine.node.split_inputs

    def failing(graph_walk, fwd_info, *args):
        if fwd_info.rid_handle == 1:
            raise RuntimeError("no such part")
        return split(graph_walk, fwd_info, *args)

    engine.node.split_inputs = failing
    batch = engine._batch("prefill", {1: cut, 2: whole}, {1: (start, start + 40)})
    assert engine.node.cg_key_info(
        "prefill", {}, per_request_input_metadata=batch.per_request_input_metadata) == "chunk"
    engine.engine.prepare_inputs(batch)
    assert list(batch.failed_requests) == [1] and list(batch.request_ids) == [2]
    leased = engine.node.cg_key_info(
        "prefill", batch.per_request_info_wrapped, per_request_input_metadata=batch.per_request_input_metadata)
    assert leased is engine.node.declare_step("prefill", [2], batch.inputs).cg_key_info is None


# -- a mixed step's rows against their own walks' steps --------------------------------------------

def _run(config: GlmLoopModelConfig, mixed: bool, *, decoding: dict[int, tuple[int, int]], prompt: tuple[int, int, int],
         started: int = 0, prune: bool = False, **pools) -> LoopEngine:
    """Requests ``decoding``, ``rid -> (prefilled, seed)``, decode a token a step while ``prompt``, ``(rid, length,
    chunk)``, prefills from its token ``started`` on, in the same steps when ``mixed`` and in steps of their own
    otherwise. Then all of them decode together."""
    engine = LoopEngine(config, None, lm=_language_model(config).to(config.dtype), prune=prune, **pools)
    rid, length, chunk = prompt
    ids, tail = _ids(length, seed=rid), 6
    chunks = [(start, min(start + chunk, length)) for start in range(started, length, chunk)]
    tokens = {}
    for other, (held, seed) in decoding.items():
        whole = _ids(held + len(chunks) + tail, seed)
        engine.prefill({other: whole[:held]})
        tokens[other] = whole[held:].tolist()
    if started:
        engine.mixed({}, {rid: (ids, 0, started)})
    for i, (start, end) in enumerate(chunks):
        step = {other: row[i] for other, row in tokens.items()}
        if mixed:
            engine.mixed(step, {rid: (ids, start, end)})
        else:
            engine.decode(step)
            engine.mixed({}, {rid: (ids, start, end)})
    rest = {other: torch.tensor(row[len(chunks):]) for other, row in tokens.items()}
    engine.feed({**rest, rid: _ids(tail, seed=99)})
    return engine


# requests inside the loop's window, past it, and past the picks: windows of 16 and 64 picks, or GLM-5.4's 128 and 2048
SMALL = dict(decoding={1: (9, 1), 2: (30, 2), 3: (90, 3)}, prompt=(4, 220, 50))
SERVED = dict(decoding={1: (300, 1), 2: (2060, 2)}, prompt=(4, 2220, 740), page_size=128, max_num_pages=64)


def _config(served: bool, **overrides) -> GlmLoopModelConfig:
    return GlmLoopModelConfig.reduced(**({**dict(
        loop_swa_window=128, index_topk=2048, max_seq_len=4096), **overrides} if served else overrides))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_a_mixed_step_is_its_rows_own_steps_bit_for_bit(dtype):
    """The prompt has passed the picks before decode rows join it, and the longest decode row has too, so every step
    picks and every row reads alike."""
    config = _config(False, dtype=dtype)
    with _RowsAlone():
        runs = [_run(config, mixed, started=70, **SMALL) for mixed in (True, False)]
    for rid in (*SMALL["decoding"], SMALL["prompt"][0]):
        ours, own = (torch.cat(run.rows[rid].hidden) for run in runs)
        assert ours.shape == own.shape and torch.equal(ours, own), (rid, float((ours - own).abs().max()))


@pytest.mark.parametrize("served", [False, True], ids=["small", "served"])
def test_a_prompt_mixes_from_its_first_token(served):
    """The prompt's rows under the picks attend all their keys through the picks in a mixed step, and densely in their
    own."""
    config, case = _config(served), SERVED if served else SMALL
    runs = [_run(config, mixed, **case) for mixed in (True, False)]
    for rid in (*case["decoding"], case["prompt"][0]):
        ours, own = (run.logits(rid) for run in runs)
        assert float((ours - own).abs().max()) < 1e-4 and torch.equal(ours.argmax(-1), own.argmax(-1))
    pool = runs[0].engine._resources[KV_LOOP_SWA]
    assert pool._streams[case["prompt"][0]]["main"].released, "the prompt's pages never left the window"
    pool.assert_pages_conserved()


def test_a_step_samples_the_same_with_the_last_layer_pruned():
    """As served, the last layer's FFN runs on each row's last token alone: decode rows' own and each chunk's end."""
    runs = [_run(_config(False), True, prune=prune, **SMALL) for prune in (False, True)]
    for rid in (*SMALL["decoding"], SMALL["prompt"][0]):
        (at, want), (at_pruned, got) = (run.sampled(rid) for run in runs)
        assert torch.equal(at, at_pruned) and float((got - want).abs().max()) < 1e-4


def test_an_image_prompts_reply_mixes_at_its_own_positions():
    """An 8x12 patch image is 24 entries and 6 positions, so past it a decode row's position trails its entries. Beside
    a text prompt's chunk each row keeps its own."""
    config, tail = _config(False), _ids(8, seed=5)
    words = _ids(20, seed=6).tolist()
    ids = torch.tensor([*words[:5], *[240] * 24, *words[5:]])
    media = Media({"offset": [5], "tokens": [24], "grid": [(1, 8, 12)], "output": ["vision_embeds"]},
                  torch.randn(24, config.hidden_size, generator=torch.Generator().manual_seed(7)))
    prompt = _ids(120, seed=8)
    logits = []
    for mixed in (True, False):
        engine = LoopEngine(config, None, lm=_language_model(config), vision=True)
        engine.prefill({1: ids}, media={1: media})
        for i, token in enumerate(tail.tolist()):
            chunk = {2: (prompt, 15 * i, 15 * (i + 1))}
            if mixed:
                engine.mixed({1: token}, chunk)
            else:
                engine.decode({1: token})
                engine.mixed({}, chunk)
        logits.append((engine.logits(1), engine.logits(2)))
    for ours, own in zip(*logits, strict=True):
        assert float((ours - own).abs().max()) < 1e-4
