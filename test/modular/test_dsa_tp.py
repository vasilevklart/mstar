"""The DSA resource, the latent pool it reads and a windowed latent attention on two ranks of a node, over a gloo group
on CPU: both attend on TRT-LLM's kernel or both on FlashInfer's, whether or not the selection is sharded, and a build
that fails on one fails on both. TRT-LLM's checks are stood in for."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Imported here, so that a spawned rank loads torch._dynamo before its gloo group (test_ar_fusion_fallback.py)
from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed import communication
from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttnBackend
from mstar.engine.resources.base import EngineResourceInfo, build_resource
from mstar.engine.resources.dsa import paged, sparse_mla, trtllm_mla
from mstar.engine.resources.dsa.config import INDEX_PLANES, DSAConfig, DSASpec
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.kv import manager as kv_manager
from mstar.engine.resources.kv.config import AuxPlanes, KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.format import KV_FORMATS, KVFormatName, KVQuant
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo

WORLD, PAGE, D, HEADS, ROWS = 2, 16, 16, 16, 90
KPOOL, TOPK = 4, 16


def _raise(*args, **kwargs):
    raise RuntimeError("injected")


def _no_memory(*args, **kwargs):
    raise torch.OutOfMemoryError("CUDA out of memory")


def _broken_gpu(*args, **kwargs):
    raise torch.AcceleratorError("CUDA error: an illegal memory access was encountered")


def _stand_in(fault: str | None) -> None:
    """A rank whose GPU and FlashInfer run TRT-LLM's kernel, but for ``fault``."""
    empty, load_error = torch.empty, trtllm_mla._load_error
    trtllm_mla.refusal = {
        "refused": lambda *args: "another GPU", "check raises": _raise, "gpu at refusal": _broken_gpu,
    }.get(fault, lambda *args: None)
    trtllm_mla._load_error = {"no kernels": lambda *args: "ConnectionError: no route"}.get(fault, lambda *args: None)
    if fault == "no memory for the probe":
        torch.empty = lambda *size, **kwargs: _raise() if size == (0,) else empty(*size, **kwargs)
    if fault == "gpu at device":
        torch.empty = lambda *size, **kwargs: _broken_gpu() if size == (0,) else empty(*size, **kwargs)
    if fault == "build":
        DSAManager._sparse_width = property(_raise)
    if fault == "pool's format":
        KV_FORMATS[KVFormatName.FP8_E4M3FN] = _raise
    if fault == "pool's pages":
        kv_manager.KVCache = _no_memory
    if fault == "pool's aux planes":  # its pages are allocated by then
        zeros = torch.zeros
        torch.zeros = lambda *size, **kwargs: (
            _no_memory() if size == (1, 32, PAGE, 3 * D) else zeros(*size, **kwargs))
    if fault == "gpu":  # each launch returns, and one of them faults as it runs
        trtllm_mla._load_error, trtllm_mla._counters = load_error, lambda *args: None
        trtllm_mla._launch, torch.cuda.synchronize = lambda *args: None, _broken_gpu
    if fault == "gpu at setup oom":  # out allocation OOMs before _launch after init fills queued a fault
        trtllm_mla._load_error, trtllm_mla._counters = load_error, lambda *args: torch.zeros(1)
        torch.empty = lambda *size, **kwargs: (
            _no_memory() if len(size) == 3 and size[2] == trtllm_mla.RANK else empty(*size, **kwargs))
        torch.cuda.synchronize = _broken_gpu


def _latents(groups: JointGroups) -> KVManager:
    """A pool of fp8 latents, whose format the ranks vote on before they allocate its pages, as they do on a GPU."""
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=48, max_seq_len=128, max_num_pages=32, page_size=PAGE,
        num_qo_heads=HEADS, layout=KVLayout.MLA, kv_lora_rank=32, qk_rope_head_dim=16, dtype=torch.bfloat16,
        aux_planes={INDEX_PLANES: AuxPlanes(num_layers=1, width=3 * D)}))
    kv.config.quant = KVQuant.unit(KVFormatName.FP8_E4M3FN, 1, 1)
    ask = trtllm_mla.keep_readable
    trtllm_mla.keep_readable = lambda pool, device, *args: ask(pool, torch.device("cuda"), *args)
    try:
        return build_resource(kv, EngineResourceInfo(
            device=torch.device("cpu"), joint_comm_group=groups, needs_remote_transfer=False,
            transfer_engine_info=TransferEngineInfo("local", "local", LocalTransferEngine("localhost"))))
    finally:
        trtllm_mla.keep_readable = ask


def _resource(groups: JointGroups, shard: bool, pages: int = 32):
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=48, max_seq_len=128, max_num_pages=pages, page_size=PAGE,
        num_qo_heads=HEADS, layout=KVLayout.MLA, kv_lora_rank=32, qk_rope_head_dim=16,
        aux_planes={INDEX_PLANES: AuxPlanes(num_layers=1, width=3 * D)}))
    dsa = DSASpec(resource_key="dsa", nodes={"LLM"}, config=DSAConfig(
        kv_cache="kv", topk=TOPK, kpool=KPOOL, sm_scale=0.1, index_head_dim=D, index_heads=HEADS, shard_prefill=shard))
    return build_resource(dsa, EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.bfloat16, joint_comm_group=groups, dependencies={"kv": kv}))


def _window(groups: JointGroups, pages: int = 32, window: int | None = PAGE):
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=48, max_seq_len=128, max_num_pages=pages, page_size=PAGE,
        num_qo_heads=HEADS, layout=KVLayout.MLA, kv_lora_rank=32, qk_rope_head_dim=16))
    attn = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
        kv_cache="kv", backend=AttnBackend.FLASHINFER_MLA, sm_scale=0.1, sliding_window=window))
    return build_resource(attn, EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.bfloat16, joint_comm_group=groups, dependencies={"kv": kv}))


def _picks(group) -> torch.Tensor:
    """One prompt's selection, which a sharded one all-gathers."""
    gen = torch.Generator().manual_seed(0)
    pages = -(-ROWS // PAGE)
    view = torch.randn(pages, PAGE, 3 * D, generator=gen)
    q, w = torch.randn(ROWS, HEADS, D, generator=gen), torch.randn(ROWS, HEADS, generator=gen)
    pos = list(range(ROWS))
    ctx = paged.DSAContext(
        pos=torch.tensor(pos, dtype=torch.int32), row_req=torch.zeros(ROWS, dtype=torch.int32),
        pages=torch.arange(pages, dtype=torch.int32), page_start=torch.zeros(1, dtype=torch.int32),
        host=paged.DSAHost(pos, [paged.DSASpan(0, ROWS, 0)], [0]), max_pools=ROWS // KPOOL, page_size=PAGE,
        topk=TOPK, kpool=KPOOL)
    return paged.select(q, w, view, ctx, group, shard_min_rows=8)


def _start(rank: int, store: str, faults: dict[int, str], shard: bool, pool: bool, out: str) -> None:
    # a collective one rank skips fails at this timeout instead of hanging the test
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=WORLD,
                            timeout=timedelta(seconds=60))
    torch.set_num_threads(1)
    try:
        group = CommGroup(rank, rank, list(range(WORLD)))
        group.cpu_group = group.device_group = dist.group.WORLD
        groups = JointGroups(tp_group=group, sp_group=CommGroup.trivial(), instance=group)
        calls = []  # every collective this rank enters, and its shape

        def noted(name, real):
            def call(tensor, *args, **kwargs):
                calls.append((name, tuple(tensor.shape)))
                return real(tensor, *args, **kwargs)
            return call

        dist.all_reduce = noted("all_reduce", dist.all_reduce)
        communication._all_gather_into_tensor = noted("all_gather", communication._all_gather_into_tensor)
        _stand_in(faults.get(rank))
        result = {"error": None}
        try:
            # a pool of 7 pages holds 112 entries, and the kernels load 128
            pages = 7 if faults.get(rank) == "small pool" else 32
            if pool:
                result["stores"] = _latents(groups).kv_cache.dtype
            if "dense workspace" in faults.values():
                if faults.get(rank) == "dense workspace":
                    from mstar.engine.resources.attn.workspace import Workspace
                    Workspace.for_device = staticmethod(_no_memory)
                _window(groups, pages, window=None)
            resource = _resource(groups, shard, pages)
            result |= {"trtllm": resource._trtllm, "window": _window(groups, pages)._trtllm,
                       "sharded": resource._shard_group is not None, "picks": _picks(resource._shard_group)}
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["calls"] = calls[:]
        # the next vote meets the other rank's next one
        result["met"] = group.agree([7, -7]) == [7, -7]
        torch.save(result, f"{out}/{rank}.pt")
    finally:
        dist.destroy_process_group()


def _ranks(tmp_path, faults: dict[int, str], shard: bool = False, pool: bool = False) -> list[dict]:
    """``pool``: the latent pool is built first, as the engine builds it."""
    mp.spawn(_start, args=(str(tmp_path / "store"), faults, shard, pool, str(tmp_path)), nprocs=WORLD)
    ranks = [torch.load(tmp_path / f"{rank}.pt") for rank in range(WORLD)]
    assert ranks[0]["calls"] == ranks[1]["calls"] and all(rank["met"] for rank in ranks), ranks
    return ranks


@pytest.mark.parametrize("shard", [False, True])
@pytest.mark.parametrize("fault", [
    None, "no kernels", "refused", "check raises", "no memory for the probe", "small pool"])
def test_the_ranks_attend_on_one_kernel(tmp_path, fault, shard):
    """Rank 0 could run TRT-LLM's in every case. The two select alike after it, through the same collectives."""
    ranks = _ranks(tmp_path, {1: fault}, shard)
    for rank in ranks:
        assert (rank["error"], rank["trtllm"], rank["window"], rank["sharded"]) == (
            None, fault is None, fault is None, shard)
    assert torch.equal(ranks[0]["picks"], ranks[1]["picks"])


def test_dense_workspace_failure_stops_peers_before_dsa(tmp_path):
    peer, failed = _ranks(tmp_path, {1: "dense workspace"})
    assert failed["error"] == "OutOfMemoryError: CUDA out of memory"
    assert peer["error"].startswith("PeerRaisedError:")
    assert [name for name, _ in peer["calls"]] == ["all_reduce"]


def test_a_build_that_fails_on_one_rank_fails_on_both(tmp_path):
    peer, failed = _ranks(tmp_path, {1: "build"})
    assert failed["error"] == "RuntimeError: injected"
    assert peer["error"].startswith("PeerRaisedError: another rank of the node raised")


@pytest.mark.parametrize("fault, error", [
    (None, None), ("pool's format", "RuntimeError: injected"), ("pool's pages", "OutOfMemoryError: CUDA out of memory"),
    ("pool's aux planes", "OutOfMemoryError: CUDA out of memory"),
])
def test_a_latent_pool_that_fails_on_one_rank_fails_on_both(tmp_path, fault, error):
    """The ranks agree on what its pages store, and then one can't build them. The other has built its own, and would go
    on to the vote of the resource that reads them, where that rank never comes."""
    peer, failed = _ranks(tmp_path, {1: fault}, pool=True)
    votes = [name for name, _ in peer["calls"]]
    if fault is None:
        assert peer["stores"] == failed["stores"] == torch.float8_e4m3fn and peer["trtllm"] and failed["trtllm"]
        return
    assert failed["error"] == error and peer["error"].startswith("PeerRaisedError: another rank of the node raised")
    # the vote on the format, and the one the build ends on
    assert votes == ["all_reduce"] * 2 and "stores" not in peer


@pytest.mark.parametrize("fault, pool, expected_votes", [
    ("gpu", False, 2),
    ("gpu at device", False, 2),
    ("gpu at refusal", False, 1),
    ("gpu at refusal", True, 1),
    ("gpu at setup oom", False, 2),
])
def test_a_gpu_that_the_probe_breaks_on_one_rank_ends_both(tmp_path, fault, pool, expected_votes):
    """The other could go on, on FlashInfer's kernel as after any reason of its peer's, and the broken one can't."""
    peer, failed = _ranks(tmp_path, {1: fault}, pool=pool)
    assert failed["error"].startswith("GpuFaultError:") and "CUDA error" in failed["error"]
    assert peer["error"].startswith("PeerRaisedError: another rank of the node raised")
    assert [name for name, _ in peer["calls"]] == ["all_reduce"] * expected_votes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="builds the plans on a GPU")
@pytest.mark.parametrize("error", [None, "ConnectionError: no route"])
def test_the_plans_a_resource_builds_are_the_agreed_kernel_s(monkeypatch, error):
    """The vote decides the eager plans and whether the pinned slots of FlashInfer's graph plans are held. Another
    rank's refusal reads as this rank's own does."""
    from mstar.engine.resources.base import CGSlotSpec
    from mstar.engine.resources.step import BucketKey

    device, votes = torch.device("cuda", 0), []

    class Peers:
        """A node whose other rank answers the kernel's load with ``error``."""
        tp_group = sp_group = CommGroup.trivial()

        def agree(self, values):
            votes.append(values)
            return [0] if error is not None and len(votes) == 2 else values

    monkeypatch.setattr(trtllm_mla, "refusal", lambda *args: None)
    monkeypatch.setattr(trtllm_mla, "_load_error", lambda *args: None)
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=512, max_seq_len=128, max_num_pages=32, page_size=PAGE,
                       num_qo_heads=HEADS, layout=KVLayout.MLA, kv_lora_rank=512, qk_rope_head_dim=0,
                       aux_planes={INDEX_PLANES: AuxPlanes(num_layers=1, width=3 * D)}, dtype=torch.bfloat16)
    resource = build_resource(
        DSASpec(resource_key="dsa", nodes={"LLM"}, config=DSAConfig(
            kv_cache="kv", topk=TOPK, kpool=KPOOL, sm_scale=0.1, index_head_dim=D, index_heads=HEADS)),
        EngineResourceInfo(device=device, joint_comm_group=Peers(),
                           dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=kv)}))
    assert len(votes) == 3 and resource._trtllm is (error is None)
    assert isinstance(resource._eager, trtllm_mla.TrtllmEagerPlans if error is None else sparse_mla.EagerSparsePlans)
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    resource.build_accelerator_graph_buffers([CGSlotSpec(bucket=bucket, slot=0, config=None)], 2, 2)
    assert (resource._planned_slots is None) is (error is None)
