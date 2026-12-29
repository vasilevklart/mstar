"""TRT-LLM's sparse MLA on CPU, its launch replaced by the torch reference: when a resource takes it, how a plan splits
its rows over a workspace, and the rows it refuses. The kernel itself is test_trtllm_mla_gpu.py's."""
import logging
import re

import pytest
import torch

from mstar.distributed.agreement import GpuFaultError
from mstar.engine.resources.attn.window_mla import WindowedMLAManager
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.dsa import sparse_mla, trtllm_mla
from mstar.engine.resources.dsa.config import DSAConfig
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.kv.format import KVFormatName, KVQuant
from mstar.platforms import current_platform
from mstar.utils.h2d import PinnedStager

CPU, CUDA = torch.device("cpu"), torch.device("cuda", 0)
HEADS, WIDTH, SCALE = 4, 6, 0.1


@pytest.fixture
def launches(monkeypatch):
    """Each launch's rows. It attends as the kernel does, by the lengths alone, and writes to ``out`` and ``lse``."""
    rows = []

    def launch(query, latent, slots, lens, workspace, counters, sm_scale, out=None, lse=None):
        rows.append(len(query))
        got, got_lse = sparse_mla.reference(
            query[..., :trtllm_mla.RANK], query[..., trtllm_mla.RANK:], latent, slots, lens.tolist(), sm_scale, True)
        out.copy_(got)
        if lse is not None:
            lse.copy_(got_lse)

    monkeypatch.setattr(trtllm_mla, "_launch", launch)
    monkeypatch.setattr(trtllm_mla, "_counters", lambda rows, heads, device: torch.zeros(1))
    return rows


def _case(rows: int):
    gen = torch.Generator().manual_seed(rows)
    latent = torch.randn(2, 32, trtllm_mla.RANK + trtllm_mla.ROPE, generator=gen).bfloat16()
    query = torch.randn(rows, HEADS, trtllm_mla.RANK + trtllm_mla.ROPE, generator=gen).bfloat16()
    slots = torch.stack([torch.randperm(64, generator=gen)[:WIDTH] for _ in range(rows)]).int()
    return latent, query.split([trtllm_mla.RANK, trtllm_mla.ROPE], dim=-1), slots


def _workspace(lse_rows: int):
    """One whose log-sum-exps fit ``lse_rows`` rows."""
    size = trtllm_mla._GUARD_BYTES + trtllm_mla._PARTIAL_BYTES + lse_rows * trtllm_mla._LSE_BYTES * HEADS
    return Workspace(torch.empty(size, dtype=torch.uint8, device=CPU), "dsa")


def _graph_plan(rows: int, pool, **kwargs):
    return trtllm_mla.TrtllmGraphPlan(
        rows, WIDTH, HEADS, SCALE, pool, PinnedStager(torch.int32), **kwargs)


def test_a_plan_attends_each_step_s_lengths_and_splits_an_lse_read_to_its_workspace(launches):
    latent, q, slots = _case(7)
    graph, eager = _graph_plan(7, _workspace(3)), trtllm_mla.TrtllmEagerPlans(_workspace(3), PinnedStager(torch.int32))
    geometry = HEADS, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE
    for lens in ([1, 2, 3, 4, 5, 6, 90], [6] * 7):  # a row attends at most the plan's width
        want, want_lse = sparse_mla.reference(*q, latent, slots, [min(n, WIDTH) for n in lens], SCALE, True)
        graph.plan(lens, *geometry)
        for plan in (graph, eager.plan(lens, WIDTH, *geometry)):
            launches.clear()
            assert torch.equal(plan.attend(*q, latent, slots), want) and launches == [7]
            out, lse = plan.attend(*q, latent, slots, return_lse=True)
            assert torch.equal(out, want) and torch.equal(lse, want_lse) and launches == [7, 3, 3, 1]


def test_a_window_s_slots_come_with_its_plan(launches):
    latent, q, slots = _case(3)
    shared = torch.zeros(5 * WIDTH + 1, dtype=torch.int32)
    graph, eager = _graph_plan(3, _workspace(3), slots=shared), trtllm_mla.TrtllmEagerPlans(
        _workspace(3), PinnedStager(torch.int32))
    lens, geometry = [2, 6, 1], (HEADS, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    want = sparse_mla.reference(*q, latent, slots, lens, SCALE)
    graph.plan(lens, *geometry, packed=slots.numpy().reshape(-1))
    assert torch.equal(shared[:3 * WIDTH].view(3, WIDTH), slots)
    assert torch.equal(graph.attend(*q, latent), want)
    assert torch.equal(eager.plan(lens, WIDTH, *geometry, packed=slots.numpy().reshape(-1)).attend(*q, latent), want)


def test_a_row_of_no_slot_is_refused(launches):
    plan = _graph_plan(2, _workspace(2))
    with pytest.raises(ValueError, match="row 1 attends 0 slots"):
        plan.plan([3, 0], HEADS, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    with pytest.raises(ValueError, match="row 0 attends -1 slots"):
        plan.plan([-1, 3], HEADS, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)


def test_non_contiguous_or_wrong_dtype_slots_are_refused(launches):
    plan = _graph_plan(2, _workspace(2))
    latent, q, slots = _case(2)
    plan.plan([3, 1], HEADS, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    with pytest.raises(ValueError, match="contiguous int32 slots"):
        plan.attend(*q, latent, slots.to(torch.int64))
    with pytest.raises(ValueError, match="contiguous int32 slots"):
        plan.attend(*q, latent, slots.T.contiguous().T)


def test_eager_workspace_is_reserved_before_seal(launches):
    """A 32 MiB workspace pool must grow the eager workspace up front so eager reads still work after seal()."""
    pool = Workspace(torch.empty(32 << 20, dtype=torch.uint8, device=CPU), "dsa")
    eager = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32), heads=HEADS)
    pool.seal()
    latent, q, slots = _case(2)
    plan = eager.plan([3, 1], WIDTH, HEADS, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    plan.attend(*q, latent, slots, return_lse=True)


def test_a_small_workspace_grows_to_what_a_launch_takes_until_it_is_sealed(launches):
    """The kernel never says that its workspace is short: it writes past it."""
    need = trtllm_mla._GUARD_BYTES + trtllm_mla._PARTIAL_BYTES + trtllm_mla._LSE_BYTES * HEADS
    pool = Workspace(torch.empty(1 << 20, dtype=torch.uint8, device=CPU), "dsa")
    latent, q, slots = _case(2)
    plan = _graph_plan(2, pool)
    assert need <= pool.tensor.numel() < need + (1 << 20)
    plan.plan([3, 1], HEADS, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    plan.attend(*q, latent, slots, return_lse=True)
    pool.seal()
    with pytest.raises(RuntimeError, match="a captured graph"):
        pool.reserve(pool.tensor.numel() + 1)


GLM = dict(heads=8, rank=512, rope=64, page_size=128)


@pytest.mark.parametrize("capability, changes, why", [
    ((10, 0), {}, None), ((10, 3), {}, None), ((10, 3), {"heads": 64}, None),
    ((9, 0), {}, "SM100 and SM103"), ((12, 0), {}, "SM100 and SM103"), (None, {}, "SM100 and SM103"),
    ((10, 3), {"rope": 0}, "512 \\+ 64 channels, not 512 \\+ 0"), ((10, 3), {"rank": 256}, "not 256"),
    ((10, 3), {"heads": 96}, "up to 64 query heads"), ((10, 3), {"page_size": 48}, "one of 48"),
])
def test_what_the_kernel_runs(monkeypatch, capability, changes, why):
    from mstar.engine.resources.attn import flashinfer_mla

    monkeypatch.setattr(current_platform, "cuda_capability", lambda device=None: capability, raising=False)
    monkeypatch.setattr(flashinfer_mla, "_flashinfer_at_least", lambda version: True)
    got = trtllm_mla.refusal(CUDA, **{**GLM, **changes})
    assert got is None if why is None else re.search(why, got)
    assert trtllm_mla.refusal(CPU, **GLM) is not None


def _pool(pages: int = 4, page_size: int = 128, fp8: bool = False) -> PagedKVConfig:
    """GLM-5.4's latents, a layer of them."""
    pool = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=576, max_seq_len=256, max_num_pages=pages, page_size=page_size,
        num_qo_heads=8, layout=KVLayout.MLA, kv_lora_rank=512, qk_rope_head_dim=64)
    pool.quant = KVQuant.unit(KVFormatName.FP8_E4M3FN, 1, 1) if fp8 else None
    return pool


def test_a_node_without_the_kernels_serves_on_flashinfer_s(monkeypatch, caplog):
    """The kernels come from a wheel or a download. A node with neither keeps the slower kernel, and says so."""
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: torch.zeros(0))
    for error, runs in (("ConnectionError: no route", False), (None, True)):
        monkeypatch.setattr(trtllm_mla, "_load_error", lambda *args, error=error: error)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert trtllm_mla.usable(_pool(), CUDA, 2048, "keys") is runs
        assert ("no route" in caplog.text and "flashinfer-cubin" in caplog.text) is not runs


def test_an_fp8_pool_is_refused_where_only_flashinfer_s_kernel_would_run(monkeypatch):
    """That kernel reads bf16 latents, so there is nothing to fall back to, on an older GPU or without the kernels."""
    fp8 = {"dtype": torch.float8_e4m3fn}
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: torch.zeros(0))
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: "it runs on SM100 and SM103")
    with pytest.raises(ValueError, match="keys: only TRT-LLM's sparse MLA attends fp8 latents, and it runs on SM100"):
        trtllm_mla.usable(_pool(), CUDA, 2048, "keys", **fp8)
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None)
    monkeypatch.setattr(trtllm_mla, "_load_error", lambda *args: "ConnectionError: no route")
    with pytest.raises(ValueError, match="no route. Leave the latent pool's `quant` out"):
        trtllm_mla.usable(_pool(), CUDA, 2048, "keys", **fp8)
    monkeypatch.setattr(trtllm_mla, "_load_error", lambda *args: None)
    assert trtllm_mla.usable(_pool(), CUDA, 2048, "keys", **fp8)


# below and at what each dtype's kernels load, on pages of 32, 64 and 128
@pytest.mark.parametrize("fp8, pages, page_size, runs", [
    (False, 3, 32, False), (False, 1, 64, False), (False, 4, 32, True), (False, 1, 128, True), (False, 5, 32, True),
    (True, 5, 32, False), (True, 7, 32, False), (True, 1, 128, False), (True, 8, 32, True), (True, 2, 128, True),
])
def test_a_pool_smaller_than_what_the_kernels_load_never_runs_them(monkeypatch, caplog, fp8, pages, page_size, runs):
    """They load a cache's first 128 entries in bf16 and 256 in fp8, whatever a row attends, and past a smaller one's
    end. DSA's picks and a window both ask. Over bf16 the pool goes to FlashInfer's kernel, and over fp8, which that one
    doesn't read, the server refuses to start."""
    asked = []
    monkeypatch.setattr(Workspace, "for_device", lambda *args, **kwargs: Workspace(torch.empty(0), "fake"))
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None)
    monkeypatch.setattr(trtllm_mla, "_load_error", lambda *args: asked.append(args))
    monkeypatch.setattr(trtllm_mla, "TrtllmEagerPlans", lambda *args, **kwargs: "TRT-LLM's")
    monkeypatch.setattr(torch, "empty", lambda *args, empty=torch.empty, **kwargs: (
        torch.zeros(0) if args == (0,) else empty(*args, **kwargs)))
    held, least = pages * page_size, 256 if fp8 else 128
    says = (f"it loads the first {least} entries of a cache in torch.{'float8_e4m3fn' if fp8 else 'bfloat16'}, and "
            f"this pool's {pages} pages of {page_size} hold {held} (max_num_pages: {least // page_size} is enough)")
    pool = _pool(pages, page_size, fp8)
    dsa = DSAConfig(kv_cache="kv", topk=2048, sm_scale=0.1, dense_below_topk=True, index_head_dim=128, index_heads=32)
    if fp8 and not runs:
        with pytest.raises(ValueError, match=re.escape(f"keys: only TRT-LLM's sparse MLA attends fp8 latents, and "
                                                       f"{says}. Leave the latent pool's `quant` out")):
            DSAManager(dsa, pool, CUDA, "keys")
        assert not asked, "no kernel is launched for a pool that can't run it"
        return
    built = [DSAManager(dsa, pool, CUDA, "keys")]
    if not fp8:  # a window's latents are bf16
        built.append(WindowedMLAManager("kv", CUDA, torch.bfloat16, pool, sm_scale=0.1, sliding_window=128))
    assert [each._trtllm for each in built] == [runs] * len(built) and len(asked) == runs * len(built)
    assert caplog.text.count(says) == (0 if runs else len(built)) and "flashinfer-cubin" not in caplog.text


def test_the_load_probe_s_cache_is_one_the_kernels_can_run_over():
    assert trtllm_mla._PROBE_PAGES * trtllm_mla.PAGE >= max(trtllm_mla.MIN_ENTRIES.values())


def test_a_failed_launch_is_a_reason_not_an_error(monkeypatch):
    trtllm_mla._load_error.cache_clear()
    monkeypatch.setattr(trtllm_mla, "_counters", lambda *args: (_ for _ in ()).throw(ImportError("no helper")))
    err = trtllm_mla._load_error(CPU, 8, 128, torch.bfloat16)
    trtllm_mla._load_error.cache_clear()
    assert err is not None and "ImportError: no helper" in err


BROKEN = "CUDA error: an illegal memory access was encountered"
NO_CUBIN = RuntimeError("no cubin for this row count")


@pytest.fixture
def probe(monkeypatch):
    """`usable` over the real load probe on CPU tensors. ``run(at, error, broken)``: its launch number ``at`` raises
    ``error``, and where ``broken`` the kernels launched so far left the GPU unusable. ``run.waits`` counts the waits
    for them."""
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None)
    monkeypatch.setattr(trtllm_mla, "_counters", lambda *args: torch.zeros(1))

    def run(at: int | None, error: Exception | None, broken: bool, fp8: bool = False) -> bool:
        launches, run.waits = [], 0

        def launch(*args):
            launches.append(args)
            if len(launches) == at:
                raise error

        def synchronize(device):
            run.waits += 1
            if broken:
                raise torch.AcceleratorError(BROKEN)

        monkeypatch.setattr(trtllm_mla, "_launch", launch)
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        trtllm_mla._load_error.cache_clear()
        try:
            return trtllm_mla.usable(_pool(), CPU, 8, "keys", dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16)
        finally:
            trtllm_mla._load_error.cache_clear()

    return run


@pytest.mark.parametrize("at", [1, 3])
def test_a_kernel_that_doesn_t_load_is_a_reason_once_the_ones_before_it_are_done(probe, caplog, at):
    """The first row count's has none, or a later one's, with two launches still running. Over bf16 FlashInfer's kernel
    serves, and over fp8 the server says what is missing."""
    assert probe(at, NO_CUBIN, broken=False) is False and probe.waits == 1
    assert "FlashInfer's slower kernel does" in caplog.text and "no cubin for this row count" in caplog.text
    with pytest.raises(ValueError, match="only TRT-LLM's sparse MLA attends fp8 latents, and RuntimeError: no cubin"):
        probe(at, NO_CUBIN, broken=False, fp8=True)
    assert probe(None, None, broken=False) is True and probe.waits == 1


def test_a_probe_with_no_memory_is_a_reason(probe):
    """The GPU still runs whatever fits, FlashInfer's kernel too."""
    assert probe(1, torch.OutOfMemoryError("CUDA out of memory"), broken=False) is False


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("at, error, broken", [
    (None, None, True), (2, torch.AcceleratorError(BROKEN), False), (3, NO_CUBIN, True),
], ids=["as it ran", "at a later launch", "before one with no kernel"])
def test_a_launch_that_breaks_the_gpu_never_reads_as_a_kernel_that_doesn_t_load(probe, caplog, at, error, broken, fp8):
    """No kernel runs on that GPU any more, so there is nothing to fall back to. It shows when the kernels are waited
    for, or at the next call, and a launch that raised for another reason doesn't hide it."""
    with pytest.raises(GpuFaultError, match="cpu failed as TRT-LLM's sparse MLA was loaded: " + BROKEN) as raised:
        probe(at, error, broken, fp8)
    assert isinstance(raised.value.__cause__, torch.AcceleratorError)
    assert "slower kernel" not in caplog.text


@pytest.mark.parametrize("broken", [False, True], ids=["healthy", "faulted"])
def test_setup_oom_drains_queued_init_work_before_falling_back(monkeypatch, broken):
    """An allocation failure before the first kernel launch still drains earlier tensor fills on the GPU."""
    real_empty, waits = torch.empty, 0
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None)
    monkeypatch.setattr(trtllm_mla, "_counters", lambda *args: torch.zeros(1))

    def empty(*size, **kwargs):
        if len(size) == 3 and size[2] == trtllm_mla.RANK:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real_empty(*size, **kwargs)

    def synchronize(device):
        nonlocal waits
        waits += 1
        if broken:
            raise torch.AcceleratorError(BROKEN)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    trtllm_mla._load_error.cache_clear()
    try:
        if broken:
            with pytest.raises(GpuFaultError, match=BROKEN):
                trtllm_mla.usable(_pool(), CPU, 8, "keys")
        else:
            assert trtllm_mla.usable(_pool(), CPU, 8, "keys") is False
    finally:
        trtllm_mla._load_error.cache_clear()
    assert waits == 1


@pytest.mark.parametrize("where", ["refusal", "device", "keep_readable"])
def test_preflight_accelerator_error_is_a_gpu_fault(monkeypatch, where):
    """A fatal CUDA error during capability or device preflight never turns into a fallback refusal."""
    real_empty = torch.empty
    if where == "refusal":
        monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: (_ for _ in ()).throw(torch.AcceleratorError(BROKEN)))
    elif where == "device":
        monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None)
        monkeypatch.setattr(
            torch, "empty",
            lambda *size, **kwargs: (_ for _ in ()).throw(torch.AcceleratorError(BROKEN)) if size == (0,)
            else real_empty(*size, **kwargs),
        )
    else:
        monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: (_ for _ in ()).throw(torch.AcceleratorError(BROKEN)))

    with pytest.raises(GpuFaultError, match=BROKEN) as raised:
        if where == "keep_readable":
            pool = _pool()
            pool.quant = KVQuant.unit(KVFormatName.FP8_E4M3FN, 1, 1)
            trtllm_mla.keep_readable(pool, CUDA, torch.bfloat16, "kv", None)
        else:
            trtllm_mla.usable(_pool(), CPU, 8, "keys")
    assert isinstance(raised.value.__cause__, torch.AcceleratorError)


class _Vote:
    """A group whose other rank says ``yes`` or not."""

    def __init__(self, yes: bool):
        self.yes, self.votes = yes, []

    def agree(self, votes):
        self.votes.append(votes)
        return [min(vote, int(self.yes)) for vote in votes]


@pytest.mark.parametrize("ours, theirs", [(True, True), (True, False), (False, True)])
def test_an_fp8_latent_pool_stays_bf16_where_a_rank_has_no_kernel_for_it(ours, theirs, monkeypatch, caplog):
    """On every rank or on none: each builds its attention by what the pool stores, and votes as it does."""
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None if ours else "it runs on SM100 and SM103")
    quant, group = KVQuant.unit(KVFormatName.FP8_E4M3FN, 1, 1), _Vote(theirs)
    pool = _pool()
    pool.quant = quant
    trtllm_mla.keep_readable(pool, torch.device("cuda"), torch.bfloat16, "kv", group)
    assert pool.quant is (quant if ours and theirs else None)
    # the pool's reader asks again, and gets the same answer
    trtllm_mla.keep_readable(pool, torch.device("cuda"), torch.bfloat16, "kv", group)
    assert group.votes == [[int(ours)]] * (2 if ours and theirs else 1)
    said = "" if ours and theirs else "it runs on SM100" if not ours else "another rank of the node can't run it"
    assert said in caplog.text and ("stay in torch.bfloat16, on 2 times the memory" in caplog.text) is bool(said)


def test_only_a_quantized_pool_on_a_gpu_asks_for_the_kernel(monkeypatch):
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: pytest.fail("asked"))
    quant = KVQuant.unit(KVFormatName.FP8_E4M3FN, 1, 1)
    for device, given in (("cuda", None), ("cpu", quant)):
        pool = _pool()
        pool.quant = given
        trtllm_mla.keep_readable(pool, torch.device(device), torch.bfloat16, "kv", None)
        assert pool.quant is given
