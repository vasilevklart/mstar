"""GLM-5.4 with its first pass's latents in fp8 (`resources.kv.quant`), on CPU: random weights through the real engine
and the torch reference of the picks' kernel. FlashInfer's dense MLA reads no fp8, so a step whose rows reach no more
entries than they pick attends them all through the picks' path, and every way to run a prompt gives one reply."""
import pytest
import torch
from test_glm_loop_mtp_engine import _config, _cpu, _ids, _language_model  # noqa: F401 - the CPU stand-ins

from mstar.engine.resources.dsa.config import INDEX_PLANES
from mstar.engine.resources.dsa.paged import DSAContext
from mstar.model.glm_loop.config import ATTN, INDEX_KEYS, KV, KV_LOOP_SWA
from mstar.model.glm_loop.tests.testing import DrawingSampler, LoopEngine

# inside the loop's window, past it, and past the picks
PROMPTS = {1: _ids(9, seed=1), 2: _ids(30, seed=2), 3: _ids(75, seed=3)}


def _engine(k: int = 0, **kwargs) -> LoopEngine:
    return LoopEngine(_config(k), None, lm=_language_model(_config(k)), sampler=DrawingSampler(0.0), **kwargs)


def test_only_the_first_pass_s_latents_are_fp8():
    engine = _engine(fp8_kv=True)
    engine.generate(PROMPTS, 4)
    resources = engine.engine._resources
    cache, window = resources[KV].kv_cache, resources[KV_LOOP_SWA].kv_cache
    assert cache.tensor.dtype == torch.float8_e4m3fn and cache.tensor.view(torch.uint8).any()
    assert cache.aux[INDEX_PLANES].dtype == window.tensor.dtype == _config(0).dtype
    assert resources[INDEX_KEYS].attends_every and resources[ATTN]._picked


@pytest.mark.parametrize("k", [0, 1, 3])
def test_a_reply_is_one_however_its_prompt_runs(k):
    whole = _engine(fp8_kv=True).generate(PROMPTS, 45)
    assert _engine(k, fp8_kv=True).generate(PROMPTS, 45) == whole
    assert _engine(k, fp8_kv=True).generate(PROMPTS, 45, chunk=13) == whole
    for rid, ids in PROMPTS.items():
        assert _engine(k, fp8_kv=True).generate({rid: ids}, 45) == {rid: whole[rid]}


def test_a_step_under_the_picks_attends_every_entry_once():
    """Its rows' slots, oldest first: two requests on their own pages, and -1 past what each row sees."""
    pos, req = torch.tensor([0, 1, 2, 3, 4, 7]), torch.tensor([0, 0, 0, 1, 1, 1])
    ctx = DSAContext(pos=pos.int(), row_req=req.int(), pages=torch.tensor([5, 2, 9], dtype=torch.int32),
                     page_start=torch.tensor([0, 1], dtype=torch.int32), host=None, max_pools=8, page_size=4, topk=8,
                     kpool=1, needs_selection=False)
    slots = ctx.every_slot()
    assert slots.dtype == torch.int32 and slots.shape == (6, 8)
    assert slots[2].tolist() == [20, 21, 22] + [-1] * 5
    assert slots[4].tolist() == [8, 9, 10, 11, 36] + [-1] * 3
    assert slots[5].tolist() == [8, 9, 10, 11, 36, 37, 38, 39]
    assert ctx.every_slot() is slots, "every layer reads the one the first built"
    ctx.needs_selection = True
    with pytest.raises(RuntimeError, match="attends its picks"):
        ctx.every_slot()
