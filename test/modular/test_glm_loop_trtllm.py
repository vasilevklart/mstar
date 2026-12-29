"""GLM-5.4's mixed steps, and under MTP a prompt's chunks between verify steps prepared ahead, on TRT-LLM's sparse MLA.
On CPU, through the real engine, with the kernel's launch replaced by the torch reference under the kernel's own terms:
it attends each row's first ``lens`` slots, and loads a slot past them unless it is -1. Both pools start as NaN, so a
row that reads an entry nobody wrote shows it. The kernel itself is test_glm_loop_gpu.py's."""
from __future__ import annotations

import sys

import pytest
import torch

sys.path.insert(0, "test/modular")

from test_glm_loop_mixed import SMALL, _cpu, _ids, _language_model, _run  # noqa: E402, F401

from mstar.engine.resources.attn.window_mla import WindowedMLAManager, WindowPlan  # noqa: E402
from mstar.engine.resources.attn.workspace import Workspace  # noqa: E402
from mstar.engine.resources.dsa import paged, sparse_mla, trtllm_mla  # noqa: E402
from mstar.engine.resources.dsa.manager import DSAManager  # noqa: E402
from mstar.engine.resources.kv.cache import KVCache  # noqa: E402
from mstar.model.glm_loop.config import KV, KV_LOOP_SWA, GlmLoopModelConfig  # noqa: E402
from mstar.model.glm_loop.tests.testing import DrawingSampler, LoopEngine  # noqa: E402
from mstar.utils.h2d import PinnedStager  # noqa: E402

CPU = torch.device("cpu")
# the log-sum-exp rows one launch's workspace holds: fewer than a step here has, so its reads split
LSE_ROWS = 7


def _config(k: int = 0) -> GlmLoopModelConfig:
    """A window of 16 and 64 picks, at the latent shape the kernel is built for."""
    return GlmLoopModelConfig.reduced(
        dtype=torch.bfloat16, kv_lora_rank=trtllm_mla.RANK, qk_rope_head_dim=trtllm_mla.ROPE, index_head_dim=64,
        mrope_section=(8, 12, 12), mtp_num_draft_tokens=k)


@pytest.fixture
def poisoned(monkeypatch):
    """Every latent of a new pool is NaN."""
    made = KVCache.__init__

    def init(self, *args, **kwargs):
        made(self, *args, **kwargs)
        self.tensor.fill_(float("nan"))

    monkeypatch.setattr(KVCache, "__init__", init)


@pytest.fixture
def kernel(monkeypatch):
    """The DSA's picks and the loop's window on TRT-LLM's plans. The rows of each launch."""
    launches = []

    def launch(query, latent, slots, lens, workspace, counters, sm_scale, out=None, lse=None):
        launches.append(len(query))
        past = torch.arange(slots.shape[1]) >= lens[:, None]
        assert (lens >= 1).all(), "a row of no slot comes back as NaN"
        assert (slots[past] == -1).all(), "the kernel loads the KV of a slot past its row's length unless it is -1"
        assert (slots[~past] >= 0).all()
        got, got_lse = sparse_mla.reference(
            query[..., :trtllm_mla.RANK], query[..., trtllm_mla.RANK:], latent, slots, lens.tolist(), sm_scale, True)
        out.copy_(got)
        if lse is not None:
            lse.copy_(got_lse)

    made = DSAManager.__init__

    def picks(self, *args, **kwargs):
        made(self, *args, **kwargs)
        # a resource off CUDA makes none
        self._eager = trtllm_mla.TrtllmEagerPlans(self._workspace, self._int_stager, heads=self.num_heads)

    def window(self, label, slot):
        plan = self._window_plans.get((label, slot))
        if plan is None:
            size = (trtllm_mla._GUARD_BYTES + trtllm_mla._PARTIAL_BYTES
                    + LSE_ROWS * trtllm_mla._LSE_BYTES * self.geometry[0])
            pool = Workspace(torch.empty(size, dtype=torch.uint8, device=CPU), "window")
            plan = self._window_plans[label, slot] = WindowPlan(
                self, eager=trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32), heads=self.geometry[0]))
        return plan

    monkeypatch.setattr(trtllm_mla, "usable", lambda *args: True)
    monkeypatch.setattr(trtllm_mla, "_launch", launch)
    monkeypatch.setattr(trtllm_mla, "_counters", lambda rows, heads, device: torch.zeros(1))
    monkeypatch.setattr(sparse_mla, "uses_kernel", lambda *args: True)
    monkeypatch.setattr(DSAManager, "__init__", picks)
    monkeypatch.setattr(WindowedMLAManager, "_eager_wrapper", window)
    return launches


def _mixed() -> list[torch.Tensor]:
    engine = _run(_config(), True, **SMALL)
    return [torch.cat(engine.rows[rid].hidden) for rid in (*SMALL["decoding"], SMALL["prompt"][0])]


def _ahead(k: int) -> tuple[dict, list]:
    """Two requests decode a step ahead of the last one's counts while a third's prompt prefills between their steps, on
    drafts of which about half are kept, and the seeds they leave."""
    engine = LoopEngine(_config(k), None, lm=_language_model(_config(k)).to(torch.bfloat16),
                        sampler=DrawingSampler(masters=True))
    settled = engine.node.sampler.resource.verify

    def verify(request_ids, logits, drafts):
        # every other row keeps its first draft, whatever it was: how much each keeps is what matters here
        right = logits.view(len(request_ids), k + 1, -1)[:, 0].argmax(-1)
        drafts[::2, 0] = right[::2]
        return settled(request_ids, logits, drafts)

    engine.node.sampler.resource.verify = verify
    prompts = {1: _ids(9, seed=1), 2: _ids(60, seed=2)}
    replies = engine.generate(prompts, 30, ahead=True, arriving={3: _ids(150, seed=3)}, chunk=40)
    for pool in (KV, KV_LOOP_SWA):
        engine.engine._resources[pool].assert_pages_conserved()
    return replies, [engine.seed(rid)[0] for rid in replies]


def test_a_mixed_step_reads_no_slot_its_rows_dont_hold(poisoned, kernel, monkeypatch):
    """Decode rows inside the window, past it and past the picks beside a prompt's chunks: rows of every length, so most
    are padded, on picks and windows alike."""
    got = _mixed()
    assert max(kernel) > LSE_ROWS and LSE_ROWS in kernel, "no read split its rows"
    assert all(torch.isfinite(rows).all() for rows in got)
    monkeypatch.undo()
    with pytest.MonkeyPatch.context() as patch:
        _cpu.__wrapped__(patch)
        want = _mixed()
    assert all(torch.equal(ours, plain) for ours, plain in zip(got, want, strict=True))


@pytest.mark.parametrize("k", [1, 3])
def test_a_verify_step_ahead_beside_a_prompt_reads_no_slot_its_rows_dont_hold(poisoned, kernel, monkeypatch, k):
    """The rows a verify step dropped stay in the pools until the next admit, which may be the prompt's."""
    replies, seeds = _ahead(k)
    assert kernel and all(len(reply) == 30 for reply in replies.values())
    assert all(torch.isfinite(seed).all() for seed in seeds)
    monkeypatch.undo()
    with pytest.MonkeyPatch.context() as patch:
        _cpu.__wrapped__(patch)
        plain, plain_seeds = _ahead(k)
    assert replies == plain and all(map(torch.equal, seeds, plain_seeds))


def test_a_slot_past_a_rows_length_is_told_apart(poisoned, kernel, monkeypatch):
    top_pools = paged.top_pools
    monkeypatch.setattr(paged, "top_pools", lambda *args: top_pools(*args).clamp(min=0))
    with pytest.raises(AssertionError, match="unless it is -1"):
        _mixed()
