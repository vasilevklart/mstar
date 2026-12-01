"""A stream's footprint is never below the pages the manager gives it."""

from __future__ import annotations

import random

import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec
from mstar.engine.resources.kv.config import (
    KVReqConfig,
    KVSpec,
    KVStep,
    PagedKVConfig,
    PrefixSpan,
    RetentionPolicy,
    StreamLayout,
)
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.resources.step import Segment, StepContext
from mstar.engine.windowing import WindowSchedule

PS = 8


def _manager(window: int | None = None, prompt_sink: bool = False) -> KVManager:
    """One layer; with ``window``, read through it, so the pool's one group keeps it, and with
    ``prompt_sink`` each request's prompt beside it."""
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=512 * PS,
        max_num_pages=512, page_size=PS,
    )
    if window is not None:
        resolve_spec_dependencies([
            KVSpec(resource_key="kv", nodes={"w"}, config=cfg),
            AttentionSpec(resource_key="attn", nodes={"w"}, config=AttentionConfig(
                "kv", sliding_window=window, layers=(0,), prompt_sink=prompt_sink,
            )),
        ])
    return KVManager(
        cfg=cfg, name="kv", joint_comm_group=None,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
        device=torch.device("cpu"), dtype=torch.float32,
    )


def _grow(
    kv: KVManager, rid: str, span: int, label: str = "main", commit: bool = True,
    retention: RetentionPolicy | None = None,
) -> int:
    step = KVStep(
        segments=(Segment(rid, label, span),), commit=commit,
        retention={} if retention is None else {(rid, label): retention},
    )
    ctx = StepContext(request_ids=(rid,), graph_walk="w", slot=0, capture=False)
    assert kv.admit(step, ctx).ok
    held = len(kv._streams[rid][label].page_indices)
    kv.plan(step, ctx)
    kv.commit(step, ctx)
    return held


def _spans(*lengths: int) -> tuple[PrefixSpan, ...]:
    return tuple(PrefixSpan(length, length, "w") for length in lengths)


def test_each_label_rounds_up_on_its_own():
    kv = _manager()
    kv.ingest_request("r")
    held = _grow(kv, "r", 3, "main") + _grow(kv, "r", 3, "uncond")
    layout = StreamLayout(spans=_spans(3))

    assert held == 2 * layout.pages({}, PS), "rounding the labels' sum once is a page short"


def test_growth_is_its_cap_times_its_slots():
    kv = _manager()
    kv.ingest_request("r")
    held = _grow(kv, "r", 5)
    for _ in range(7):
        held = _grow(kv, "r", 2)
    layout = StreamLayout(spans=_spans(5), growth=(("decode_loop", 2),))

    assert held == layout.pages({"decode_loop": 7}, PS) == 3


def test_scratch_counts_once_however_often_it_runs():
    kv = _manager()
    kv.ingest_request("r")
    held = _grow(kv, "r", 6)
    for _ in range(3):
        held = max(held, _grow(kv, "r", 11, commit=False))
    layout = StreamLayout(spans=_spans(6), scratch=11)

    assert held == layout.pages({}, PS) == 3


def test_a_window_holds_its_peak_not_its_sum():
    for prefix, budget, window in [(13, 24, 9), (16, 16, 16), (5, 40, 7), (0, 3, 12)]:
        kv = _manager()
        kv.ingest_request("r")
        policy = RetentionPolicy(context_budget=budget, protected_prefix=prefix)
        peak = _grow(kv, "r", prefix) if prefix else 0
        for _ in range(12):
            peak = max(peak, _grow(kv, "r", window, commit=False))
            peak = max(peak, _grow(kv, "r", window, retention=policy))
        layout = StreamLayout(
            spans=_spans(*([prefix] if prefix else []), *[window] * 12),
            scratch=window, retention=policy,
        )

        assert peak <= layout.pages({}, PS), f"{prefix=} {budget=} {window=}: a window outgrew its footprint"
        assert layout.pages({}, PS) - peak <= 1, f"{prefix=} {budget=} {window=}: the footprint over-counts"


def test_a_window_denoised_before_its_commit_counts_once():
    schedule, per_unit, prompt = WindowSchedule(10, 4, overlap_units=1), 3, 6
    kv = _manager()
    kv.ingest_request("r")
    peak = _grow(kv, "r", prompt)
    windows = []
    for plan in schedule.windows():
        commit = (plan.commit_end - plan.commit_start) * per_unit
        peak = max(peak, _grow(kv, "r", plan.units * per_unit, commit=False), _grow(kv, "r", commit))
        windows.append(PrefixSpan(commit, commit, "w", scratch=plan.units * per_unit))
    layout = StreamLayout(spans=(*_spans(prompt), *windows))

    assert peak == layout.pages({}, PS), "the last window's denoise is counted on top of its commit"


def test_a_window_holds_every_span_its_one_step_writes():
    """The VLM scaffold writes a media prompt as text and pad runs, a span each, in one step. Sizing the window by its
    largest span left a 1024-token window 128 pages of 16 for a step that writes 191."""
    lengths, caps, policy = (200, 1000, 800, 1000, 50), {"decode_loop": 100}, RetentionPolicy(context_budget=1024)
    spans = tuple(PrefixSpan(length, length, "w", opens_step=i == 0) for i, length in enumerate(lengths))
    split = StreamLayout(spans=spans, growth=(("decode_loop", 1),))
    whole = StreamLayout(spans=_spans(sum(lengths)), growth=(("decode_loop", 1),))

    # the step's 191 pages, on none, since it is the stream's first
    assert split.pages(caps, 16, policy) == whole.pages(caps, 16, policy) == 191, (
        "the window group would hold fewer pages than the step that writes the prompt"
    )


def test_a_window_group_never_outgrows_its_footprint():
    """A pool whose layers all keep a window releases at every commit, so a step holds what it
    writes on top of what the last commit kept, however a prompt's steps are chunked, with the
    non-committing steps a span's or the layout's scratch allows."""
    rng = random.Random(0)
    for case in range(400):
        window = rng.choice((3, 8, 13, 24, 40))
        kv = _manager(window, prompt_sink=case % 2 == 1)
        lengths = [rng.randint(1, 60) for _ in range(rng.randint(1, 4))]
        spans = tuple(
            PrefixSpan(n, n, "w", scratch=rng.choice((0, 0, n + rng.randint(0, 9))),
                       opens_step=not i or rng.random() < 0.5)
            for i, n in enumerate(lengths)
        )
        slots, cap = rng.choice((1, 2)), rng.randint(0, 30)
        layout = StreamLayout(spans=spans, growth=(("loop", slots),), scratch=rng.choice((0, 0, 5, 17)))
        # a pool that keeps the prompt protects each stream's own (`KVGroup.retention_for`)
        retention = kv.config.groups[0].retention_for(layout)
        kv.ingest_request("r", KVReqConfig(kv_layout={"main": layout}, loop_caps={"loop": cap}))
        peak = 0
        for step in layout.steps():
            # a non-committing step first writes up to the step's scratch, as a denoised window does
            scratch, offset = 0, 0
            for span in step:
                scratch, offset = max(scratch, offset + span.scratch), offset + span.length
            if scratch:
                peak = max(peak, _grow(kv, "r", scratch, commit=False))
            left = offset
            while left:
                chunk = rng.randint(1, left)
                peak = max(peak, _grow(kv, "r", chunk))
                left -= chunk
        for _ in range(cap):
            peak = max(peak, _grow(kv, "r", slots))
        if layout.scratch:
            peak = max(peak, _grow(kv, "r", layout.scratch, commit=False))
        footprint = layout.pages({"loop": cap}, PS, retention)
        assert peak <= footprint, f"case {case}: {layout} at cap {cap} held {peak} pages, past {footprint}"


def test_a_window_group_counts_its_prompt_on_nothing():
    """The stream's first step starts on no tokens, so a prompt about as long as the window is
    counted at what it writes, not at the window plus it: Gemma 4's 1,040-token prompt and 256
    decode steps hold 9 pages of 128 under a 1,024-token window, not the 11 every token takes."""
    layout = StreamLayout(spans=_spans(1040), growth=(("decode_loop", 1),))
    window = RetentionPolicy(context_budget=1024)
    assert layout.pages({"decode_loop": 256}, 128) == 11
    assert layout.pages({"decode_loop": 256}, 128, window) == 9
    # and a page past its peak at most, run through a pool that keeps the window
    kv = _manager(24)
    retention = kv.config.groups[0].retention
    kv.ingest_request("r")
    peak = _grow(kv, "r", 30)
    for _ in range(40):
        peak = max(peak, _grow(kv, "r", 1))
    layout = StreamLayout(spans=_spans(30), growth=(("decode_loop", 1),))
    assert 0 <= layout.pages({"decode_loop": 40}, PS, retention) - peak <= 1
