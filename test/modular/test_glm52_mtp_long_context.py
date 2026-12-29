"""GLM-5.2's MTP under dsa_long_context, on CPU: verify steps of two and more drafts whose rows reach past
``index_topk``, over latents in fp32 and in fp8 (`resources.kv.quant`), whose one read is the picks' kernel. Eager
steps, and steps planned as a replay's are, into a capture slot's buffers."""
from __future__ import annotations

import pytest
import torch
from test_glm52_mtp_engine_cycle import (  # noqa: F401 - the CPU stand-ins
    _cfg,
    _drive,
    _Driver,
    _force_cpu_flashinfer,
    _fwd_info,
    _model,
    _next,
)

from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.engine.state import positions, selects, settle, verify
from mstar.model.glm52.config import INDEX_KEYS, KV
from mstar.model.glm52.submodules import Glm52LLMSubmodule
from mstar.model.glm52.tests.testing import POSITIONS

TOPK, PROMPT, REPLY = 16, 9, 24


def _long_context(k: int):
    cfg = _cfg(k, True)
    cfg.dsa_long_context, cfg.index_topk, cfg.max_seq_len = True, TOPK, 96
    return cfg


class _LongDriver(_Driver):
    """``captured``: each decode step is planned on a capture slot, as a replay plans it, and the forward then reads
    what the graph would. Its rows are on the device alone, and it picks however short they are."""

    def __init__(self, k: int, rids: list[str], captured: bool, fp8_kv: bool, model=None):
        cfg = _long_context(k)
        super().__init__(Glm52LLMSubmodule(model or _model(_long_context(3)), cfg), cfg, rids, fp8_kv=fp8_kv)
        self.captured, self.steps = captured, 0
        self.block = k + 1
        self.resources[KV].build_accelerator_graph_buffers([], len(rids), len(rids) * self.block)
        # page-locked memory needs a GPU, and nothing here copies out of it asynchronously
        self.resources[POSITIONS]._pinned_pos_ids_buffer = lambda key, n: torch.empty(n, dtype=torch.long)

    def lease(self, walk, rids):
        if walk != "decode" or not self.captured:
            return None
        self.steps += 1
        bucket = BucketKey("decode", bs=len(rids), num_tokens=len(rids) * self.block)
        return SlotLease(slot=self.steps % 2, bucket=bucket)


@pytest.fixture
def dense_reads(monkeypatch) -> list:
    """Each read of every entry through FlashInfer's dense MLA, which reads no fp8."""
    reads, run = [], FlashInferMLAManager.run
    monkeypatch.setattr(FlashInferMLAManager, "run", lambda self, *args, **kwargs: (
        reads.append(self) or run(self, *args, **kwargs)))
    return reads


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
@pytest.mark.parametrize("k", [2, 3])
def test_a_reply_over_fp8_latents_is_plain_decodes_past_the_picks(k, captured, dense_reads):
    """The prompt and the first steps stay under the picks, and the reply goes past them. Each draft pass after the
    first used to ask an fp8 pool for a read of every entry there, which raised."""
    model, prompt = _model(_long_context(3)), torch.arange(PROMPT) + 3
    assert PROMPT < TOPK < PROMPT + REPLY - 2 * (k + 1)
    replies = [
        _drive(_LongDriver(drafts, ["r0"], captured and drafts > 0, True, model), prompt,
               _fwd_info("r0", REPLY, True)).tolist()
        for drafts in (0, k)
    ]
    assert replies[0] == replies[1] and len(replies[1]) == REPLY
    assert len(set(replies[0])) > 3, "a degenerate reply"
    assert not dense_reads


@torch.no_grad()
@pytest.mark.parametrize("fp8_kv", [False, True], ids=["fp32", "fp8"])
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
def test_a_draft_attends_what_its_row_of_the_block_does(captured, fp8_kv, dense_reads, monkeypatch):
    """A draft pass runs the MTP layer at one row of the block. Past the picks it picks over the keys of the rows before
    it in the block and of the steps before, and none after its own, as the pass over the whole block does. So both give
    that row one output, and no row of such a step attends densely."""
    k, rids = 3, ["a", "b"]
    driver = _LongDriver(k, rids, captured, fp8_kv)
    sub, block, gaps, picked = driver.sub, k + 1, [], []
    lm, select = sub.language_model, DSAManager.select
    monkeypatch.setattr(DSAManager, "select", lambda self, *args, **kwargs: (
        picked.append(select(self, *args, **kwargs)) or picked[-1]))

    def verify_step(engine_inputs):
        seed = sub.seed.read(0).fields
        n, at = len(rids), positions(sub.kv)[:len(rids) * block]
        assert selects(sub.state_handles[INDEX_KEYS])
        assert (driver.resources[INDEX_KEYS].current().host is None) == captured
        ids = torch.randint(3, 200, (n, block), generator=torch.Generator().manual_seed(len(gaps)))
        ids[:, 0] = seed["token"]
        hidden, embeds = sub._hidden(ids.view(-1), at), lm.model.embed_tokens(ids.roll(-1, 1).view(-1))
        rows, by_row = {}, (x.view(n, block, -1).unbind(1) for x in (embeds, hidden, at + 1))
        picked.clear()
        drafts = [lm.mtp.forward_block_row(e, h, p[:, 0], row, block, rows)[0]
                  for row, (e, h, p) in enumerate(zip(*by_row, strict=True))]
        tokens, accepted = verify(sub.sampler, sub.lm_head(hidden), ids[:, 1:])
        settle(sub.kv, accepted + 1)
        sub._stage_verdict(engine_inputs, torch.cat([tokens, accepted[:, None]], 1))
        whole = lm.mtp(embeds, hidden, at + 1)[0].view(n, block, -1)
        *passes, whole_picks = (picks.view(n, block, -1) for picks in picked)
        assert len(passes) == block and whole_picks[..., :TOPK].min() >= 0
        for row, picks in enumerate(passes):
            assert torch.equal(picks[:, row].sort().values, whole_picks[:, row].sort().values), f"row {row}'s picks"
        gaps.append(((torch.stack(drafts, 1) - whole).abs().max() / whole.abs().max()).item())
        sub._write_seed(whole[torch.arange(n), accepted], tokens[torch.arange(n), accepted])
        return {}

    monkeypatch.setattr(sub, "_mtp_decode", verify_step)
    infos = {rid: _fwd_info(rid, 40, True, prompt_len=n) for rid, n in (("a", TOPK + 4), ("b", TOPK + 11))}
    outs = driver.step("prefill", {
        rid: (info, {"text_inputs": [torch.randint(3, 200, (info.step_metadata["prompt_len"],))]})
        for rid, info in infos.items()})
    dense_reads.clear()
    for _ in range(6):
        outs = driver.step("decode", {rid: (infos[rid], _next(outs[rid])) for rid in rids})
    # up to 1e-5 as measured, over fp8, and 1e-2 where a draft picks without the keys of the block's rows before it
    assert len(gaps) == 6 and max(gaps) < 1e-4, gaps
    assert not dense_reads
