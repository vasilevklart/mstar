"""Resident planning of verify steps over MLA latents, on CPU: a pool that keeps every entry, with DSA's index keys on
its pages, beside one whose streams keep a window. ``gather`` runs the ops a capture records, and what it lays out for
the attention kernels is checked against each request's true length, the host's page lists and `window_slots`, at lag 1
and at lag 2, where the host's lengths still count entries the last steps didn't keep."""
from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_resident_verify import CPU, SPAN, WALK, _Clock, _Node, _stub_transfer  # noqa: F401 - the pools' transfers

from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager
from mstar.engine.resources.attn.window_mla import WindowedMLAManager, window_slots
from mstar.engine.resources.dsa.config import INDEX_PLANES, DSAConfig
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.dsa.paged import attn_lens
from mstar.engine.resources.kv.config import (
    AuxPlanes,
    KVLayout,
    KVReqConfig,
    PagedKVConfig,
    RetentionPolicy,
    StreamLayout,
)
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.resources.resident import ResidentPlanner, build_planner
from mstar.engine.state import Array, LatentAttend, LatentEntry, Layout, Read, Span, Window
from mstar.engine.state.adapters import build_specs, kv_layouts

WINDOW, TOPK, PAGE, WIDTH = 6, 16, 4, 16


class _Plans(dict):
    """The captured plans a resource gathers into: each keeps the last lengths and slots it was handed."""

    def __missing__(self, key):
        made = self[key] = SimpleNamespace()
        made.gather = lambda lens, slots=None: made.__dict__.update(lens=lens.tolist(), slots=slots)
        return made


class _Latents(_Node):
    """`_Node` on GLM-5.4's pools: ``kv``, whose picks a DSA resource makes, and ``swa``, read through a window."""

    def __init__(self, lag: int, max_bs: int = 4, page: int = PAGE, window: int = WINDOW, max_len: int = 256,
                 ring: RetentionPolicy | None = None, kept: RetentionPolicy | None = None):
        """``ring`` is what the window pool sizes its rows by, and ``kept`` what each request's layout keeps: a
        verifying window's own by default."""
        self.page, self.window, self.swa_window = page, None, window
        latent = dict(num_layers=1, num_kv_heads=1, head_dim=8, num_qo_heads=2, max_seq_len=max_len, max_num_pages=256,
                      page_size=page, layout=KVLayout.MLA, kv_lora_rank=6, qk_rope_head_dim=2)
        ring = ring or RetentionPolicy(context_budget=window + 2 * SPAN - 2)
        kept = kept or ring
        configs = {"kv": PagedKVConfig(**latent, aux_planes={INDEX_PLANES: AuxPlanes(num_layers=1, width=WIDTH)}),
                   "swa": PagedKVConfig(**latent)}
        configs["swa"].stream_retention = ring
        self.pools = {name: KVManager(cfg=cfg, name=name, joint_comm_group=None, transfer_engine_info=None, device=CPU,
                                      dtype=torch.float32) for name, cfg in configs.items()}
        for pool in self.pools.values():
            pool._cg_max_seq_len = 64
        self.kv, swa = self.pools["kv"], self.pools["swa"]
        ingest = swa.ingest_request
        swa.ingest_request = lambda rid, _: ingest(rid, KVReqConfig(kv_layout={"main": StreamLayout(retention=kept)}))
        self.rope = RopeManager(PositionConfig(kv_cache="kv"), CPU, max_seq_len=max_len, head_dim=8)
        self.rope._pinned_pos_ids_buffer = lambda key, n: torch.empty(n, dtype=torch.long)
        self.picks = DSAManager(
            DSAConfig(kv_cache="kv", topk=TOPK, sm_scale=1.0, dense_below_topk=True, index_head_dim=WIDTH),
            configs["kv"], CPU)
        reads = dict(device=CPU, dtype=torch.float32, sm_scale=1.0, verify_span=SPAN)
        self.attn = FlashInferMLAManager("kv", kv_config=configs["kv"], picks="picks", **reads)
        self.loop = WindowedMLAManager("swa", kv_config=configs["swa"], sliding_window=window, **reads)
        # the kernels of a Blackwell GPU, whose plans take tensors from the device
        self.picks._trtllm = self.loop._trtllm = True
        self.picks._sparse_plans, self.loop._window_plans = _Plans(), _Plans()
        self.resources = {**self.pools, "rope": self.rope, "picks": self.picks, "attn": self.attn, "loop": self.loop}
        self.planner = ResidentPlanner("n", {WALK}, self.resources, CPU, max_bs=max_bs, max_span=SPAN)
        self.clock, self.lag = _Clock(), lag
        self.truth, self.extra_truth, self._captured = {}, {"swa": {}}, set()

    def _check_addressing(self, rids, bucket, slot) -> None:
        super()._check_addressing(rids, bucket, slot)
        at = [[self.truth[rid] + j for j in range(SPAN)] for rid in rids]
        # the picks: each row's position and request, its request's pages, and what its length lets it attend
        rows, reqs, room = self.picks._rows_layout(bucket)
        buf, width = self.picks._cg_buffer(bucket, slot).tolist(), room // reqs
        plan = self.picks._sparse_plans[WALK, slot, rows]
        assert buf[:len(rids) * SPAN] == sum(at, [])
        assert buf[rows:2 * rows] == [i for i in range(reqs) for _ in range(SPAN)]
        for i, rid in enumerate(rids):
            start = 2 * rows + reqs + buf[2 * rows + i]
            stream = self.kv._streams[rid]["main"]
            pages = -(-(self.truth[rid] + SPAN) // self.page)
            assert buf[start:start + pages] == list(stream.page_indices)[:pages] and pages <= width
        assert plan.lens[:len(rids) * SPAN] == attn_lens(sum(at, []), TOPK, 1)
        # the window: the slots the host lays out from the true lengths, off what the stream still holds
        swa, size = self.pools["swa"], self.swa_window
        window = next(each for key, each in self.loop._window_plans.items() if (key.bucket, key.slot) == (bucket, slot))
        state = swa._static_plan_state(slot, ("main", 0), bucket.num_tokens)
        for i, rid in enumerate(rids):
            stream, true = swa._streams[rid]["main"], self.extra_truth["swa"][rid]
            held = true + SPAN - stream.released
            pages = np.array(list(stream.page_indices)[:-(-held // self.page)], dtype=np.int32)
            lens, slots = window_slots(np.array([0, SPAN]), np.array([0, len(pages)]), pages, np.array([held]),
                                       self.page, size, packed=False)
            mine = slice(i * SPAN, (i + 1) * SPAN)
            assert window.lens[mine] == lens.tolist(), f"row {rid}'s windows"
            assert window.slots[mine].tolist() == slots.reshape(SPAN, size).tolist(), f"row {rid}'s window slots"
            writes = [(int(pages[(e - stream.released) // self.page]), e % self.page) for e in range(true, true + SPAN)]
            assert list(zip(state.token_to_page[mine].tolist(), state.token_to_cache[mine].tolist(),
                            strict=True)) == writes, f"row {rid}'s window writes"
        for rows_of in (plan.lens, window.lens):
            assert min(rows_of) >= 1, "a padding row attends nothing, which the kernels answer with NaN"

    def check_lengths(self) -> None:
        for name, truths in (("kv", self.truth), ("swa", self.extra_truth["swa"])):
            for rid, true in truths.items():
                slot, stream = self.planner.slot_of(rid), self.pools[name]._streams[rid]["main"]
                if slot is not None:
                    assert self.device_len(rid, name) == true, f"{name}: row {rid}'s device length"
                    assert int(self.pools[name]._resident.host_len[slot]) == stream.stored_len + stream.released >= true


@pytest.mark.parametrize("lag", [1, 2])
@pytest.mark.parametrize("seed", range(4))
def test_the_graph_lays_out_picks_and_windows_from_the_device_length(lag, seed):
    """Rows that keep 1 to SPAN entries a step, across pages, past the picks, and past the window's ring many times
    over: each step's rows are the ones a host plan of the settled lengths gives."""
    rng = random.Random(seed)
    node = _Latents(lag)
    for rid, n in ((1, 1), (2, 7), (3, 23)):
        node.prefill(rid, n)
    for _ in range(30):
        node.step([1, 2, 3], {r: rng.randint(1, SPAN) for r in (1, 2, 3)}, bs=4)
        node.check_lengths()
    assert all(node.pools["swa"]._streams[rid]["main"].released >= 8 * PAGE for rid in (1, 2, 3))


@pytest.mark.parametrize("lag", [1, 2])
def test_requests_that_leave_and_return_take_their_window_with_them(lag):
    """A batch whose rows change every few steps, with a plan thrown away between: a request that runs again is where
    its last step left it, in both pools."""
    rng = random.Random(lag)
    node = _Latents(lag)
    for rid, n in ((1, 3), (2, 9), (3, 17), (4, 30), (5, 2)):
        node.prefill(rid, n)
    for i in range(24):
        rids = rng.sample([1, 2, 3, 4, 5], rng.randint(1, 4))
        if i % 5 == 4:
            node.abandon(rids, bs=4)
        node.step(rids, {r: rng.randint(1, SPAN) for r in rids}, bs=4)
        node.check_lengths()


@pytest.mark.parametrize("lag", [1, 2])
@pytest.mark.parametrize("scratch", [0, 7, 256])
def test_a_request_s_own_scratch_leaves_its_window_in_the_ring(lag, scratch):
    """A window of 128 on pages of 128 under blocks of 4. A request's layout may declare more scratch than a verify step
    takes, for a step that keeps nothing. The ring of 3 pages is sized once for every request, and at 256 the stream
    used to hold each page past it: 384 entries gave none back, and the next block's needed a fourth."""
    size, page = 128, 128
    array = Array("swa", nodes={"LLM"}, layers={0}, max_len=1024, verify_span=SPAN,
                  entry=LatentEntry(rank=6, rope_dim=2),
                  reads={"attn_swa": Read(mask=Window(size), op=LatentAttend(2, scale=1.0))})
    (ring,) = [spec.config.stream_retention for spec in build_specs([array]) if spec.resource_key == "swa"]
    layout = Layout(spans=(Span("ids", "prefill", 384, 384, "text_inputs"),), growth=(("decode_loop", 1),),
                    scratch=scratch)
    laid_out = kv_layouts([array], {"swa": {"main": layout}}, {})["swa"]["main"]
    assert laid_out.scratch == max(scratch, 2 * SPAN - 1), "admission still books what the step writes"
    node = _Latents(lag, page=page, window=size, max_len=1024, ring=ring, kept=laid_out.retention)
    node.prefill(1, 384)
    node.prefill(2, 127)
    rng = random.Random(lag)
    for _ in range(80):
        node.step([1, 2], {rid: rng.randint(1, SPAN) for rid in (1, 2)}, bs=2)
        node.check_lengths()
    (group,) = node.pools["swa"]._resident.windows
    assert group.ring == 3 and ring == laid_out.retention
    assert node.pools["swa"]._streams[1]["main"].released >= 3 * page


def _planner(node: _Latents, **replaced):
    resources = {**node.resources, **replaced}
    return build_planner("n", {WALK}, resources, dict.fromkeys(resources, ("n",)), CPU, 4)


def test_only_picked_reads_skip_the_dense_workspace():
    node = _Latents(2)
    picked = FlashInferMLAManager("kv", device=CPU, dtype=torch.float32, sm_scale=1.0,
                                  kv_config=node.kv.config, picked=True)
    picked.seal_capture_buffers()
    assert picked._workspace is None
    assert node.attn._workspace is not None and node.loop._workspace is not None


def test_only_reads_the_graph_can_lay_out_go_resident():
    """TRT-LLM's kernels take the rows as tensors. A dense MLA read, and FlashInfer's kernel for either, plan on the
    host, and so keep the whole node there."""
    node = _Latents(2)
    planner, why = _planner(node)
    assert planner is not None and planner.max_span == SPAN, why
    dense = FlashInferMLAManager("kv", device=CPU, dtype=torch.float32, sm_scale=1.0, kv_config=node.kv.config)
    planner, why = _planner(node, attn=dense)
    assert planner is None and "every entry" in why
    for each in (node.picks, node.loop):
        each._trtllm = False
        planner, why = _planner(node)
        assert planner is None and "on the host" in why
        each._trtllm = True


def test_a_resident_step_s_dense_read_is_refused():
    """Its replays plan none, so the read would attend what the capture's own plan held."""
    node = _Latents(2)
    node.attn._current_plan_states["main"] = object()
    node.attn.resident_gather(None)
    for call in (node.attn._taken, lambda label: node.attn._taken(label, run=True)):
        with pytest.raises(RuntimeError, match="its replays don't make"):
            call("main")
    node.attn.resident_commit(None)
    assert node.attn._taken("main") is node.attn._current_plan_states["main"]
