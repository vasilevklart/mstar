"""A looped layer's two banks of MLA latents over real resources, for the window tests on CPU and CUDA.

``kv`` holds the first cycle's latents, read at the positions the key array ``keys`` picks, and ``swa`` the second
cycle's, read through a `Window`. `TwoBanks.step` runs a step of both cycles through the handles, admit to commit, as
an engine step does, and `TwoBanks.expected` computes it from every entry ever written, by position: one fp64 softmax a
query over its picks in the first bank and the window in the second, a position both hold twice."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.resources.base import EngineResourceInfo, build_resource
from mstar.engine.resources.kv.config import KVReqConfig
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Causal,
    Entry,
    LatentAttend,
    LatentEntry,
    Layout,
    Read,
    Selected,
    Span,
    TensorType,
    TopK,
    Window,
    add_read,
    selects,
)
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, build_specs, kv_layouts, state_steps
from mstar.utils.mla_banks import merge_mla_banks

SCALE = 0.0625
# the second cycle reruns the first's last layers, whose pool layers count from 0
KV_LAYERS, LOOP_LAYERS = (3, 4, 5), (4, 5)


def banks(*, rank, rope, heads, dim, index_heads, topk, window, max_len, dtype, verify_span=1) -> list[Array]:
    nodes, attend = frozenset({"LLM"}), LatentAttend(heads, scale=SCALE)
    entry = LatentEntry(rank=rank, rope_dim=rope, dtype=dtype)
    common = {"nodes": nodes, "max_len": max_len, "verify_span": verify_span}
    return [
        Array("kv", layers=frozenset(KV_LAYERS), entry=entry,
              reads={"attn": Read(mask=Selected("keys"), op=attend)}, **common),
        Array("keys", layers=frozenset(LOOP_LAYERS), entry=Entry({"k": TensorType((dim,), dtype=dtype)}),
              reads={"index": Read(mask=Causal(), op=TopK(topk, heads=index_heads))}, **common),
        Array("swa", layers=frozenset(LOOP_LAYERS), entry=entry,
              reads={"attn_swa": Read(mask=Window(window), op=attend)}, **common),
    ]


class TwoBanks:
    def __init__(self, device: torch.device, *, page: int = 8, pages: int = 64, seed: int = 0, offload_pages: int = 0,
                 **geometry):
        """``pages`` size the window's pool; the first cycle's always holds every entry. ``offload_pages`` is the
        window pool's host tier."""
        self.g = SimpleNamespace(**geometry)
        self.device, self.page = device, page
        self.arrays = banks(**geometry)
        specs = build_specs(self.arrays)
        for spec in specs:
            if spec.resource_key == "kv":
                spec.config.apply_yaml_overrides(page_size=page, max_num_pages=8 * geometry["max_len"] // page)
            if spec.resource_key == "swa":
                spec.config.apply_yaml_overrides(page_size=page, max_num_pages=pages, cpu_offload_pages=offload_pages)
        by_key = resolve_spec_dependencies(specs)
        transfer = TransferEngineInfo("local", "local", LocalTransferEngine("localhost"))
        self.resources = {
            key: build_resource(spec, EngineResourceInfo(
                device=device, compute_dtype=self.g.dtype, transfer_engine_info=transfer, needs_remote_transfer=False,
                dependencies={d: by_key[d] for d in spec.depends_on()}))
            for key, spec in by_key.items()
        }
        for resource in self.resources.values():
            resource.bind_dependencies(self.resources)
        self.runner = StepRunner(self.resources, node_resources={"LLM": list(self.resources)})
        resolved = _resolve(self.arrays, StateSetup())
        self.handles = {a.name: build_handle(a, self.resources, resolved) for a in self.arrays}
        self.gen = torch.Generator().manual_seed(seed)
        # per loop layer, the slots the last forward picked, or None where it attended every entry
        self.picked: list[torch.Tensor | None] = []
        # the last `expected` with each value's magnitude in its place, what a rounding is relative to
        self.magnitude: torch.Tensor | None = None
        # rid -> per written position, on the host: each layer's latents in the two banks, and its key
        self.log: dict[str, dict[str, torch.Tensor]] = {}

    def open(self, rid: str, prompt: int, max_new: int = 4096, scratch: int = 0) -> None:
        layout = Layout(spans=(Span("ids", "prefill", prompt, prompt, "text_inputs"),), growth=(("decode_loop", 1),),
                        scratch=scratch)
        layouts = kv_layouts(self.arrays, {"kv": {"main": layout}, "swa": {"main": layout}}, {})
        for name, labels in layouts.items():
            request = KVReqConfig(needed_labels=["main"])
            request.apply_conductor_config(kv_layout={label: each.row() for label, each in labels.items()},
                                           loop_caps={"decode_loop": max_new})
            self.resources[name].ingest_request(rid, overrides=request)
        self.log[rid] = {name: torch.empty(0, len(LOOP_LAYERS), width) for name, width in (
            ("kv", self.g.rank + self.g.rope), ("swa", self.g.rank + self.g.rope), ("keys", self.g.dim))}

    def draw(self, rows: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        """A step's inputs, [tokens, loop layers, ...] in the arrays' dtype."""
        g, tokens, layers = self.g, sum(n for _, n in rows), len(LOOP_LAYERS)

        def randn(*shape):
            return torch.randn(tokens, layers, *shape, generator=self.gen).to(g.dtype)

        return {
            "kv": randn(g.rank + g.rope), "swa": randn(g.rank + g.rope), "keys": randn(g.dim),
            "q": randn(g.heads, g.rank), "q_pe": randn(g.heads, g.rope), "index_q": randn(g.index_heads, g.dim),
            "weights": randn(g.index_heads).float(), "q2": randn(g.heads, g.rank), "q2_pe": randn(g.heads, g.rope),
        }

    def begin(self, rows, walk: str, lease=None, verify: bool = False, capture: bool = False,
              state: dict[str, ArrayStep] | None = None) -> SubmoduleStep:
        """Admit and plan a step of ``rows``, and open its calls unless it replays a graph. A row whose id is a
        negative int is a bucket's padding. ``state``: the arrays it takes and how, every one by default."""
        step = SubmoduleStep(segments=[Segment(rid, "main", n) for rid, n in rows], state=state or {
            name: ArrayStep(verify=verify) for name in self.handles})
        step = state_steps(step, self.handles, graph_walk=walk, leased=lease is not None)
        rids = tuple(rid for rid, _ in rows)
        ctx = StepContext(request_ids=tuple(rid for rid in rids if not isinstance(rid, int)), graph_walk=walk, slot=0,
                          capture=capture, slot_lease=lease)
        if len(ctx.request_ids) < len(rids):
            ctx.set_padded_rids(rids)
        step.set_ctx(ctx)
        outcome = self.runner.admit(step)
        assert outcome.ok, outcome
        self.runner.plan(step)
        if not ctx.replays:
            step.begin_calls()
        return step

    def end(self, step: SubmoduleStep) -> None:
        step.check_calls()
        self.runner.commit(step)
        step.commit_calls()
        step.end_calls()

    def forward(self, x: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """Both cycles: the first writes ``kv`` and picks, the second writes ``swa`` and reads both banks."""
        kv, keys, swa = self.handles["kv"], self.handles["keys"], self.handles["swa"]
        r, picks, out = self.g.rank, [], []
        self.picked = picks
        for i, layer in enumerate((KV_LAYERS[0], *LOOP_LAYERS)):
            j = max(i - 1, 0)
            kv.add(layer, ckv=x["kv"][:, j, :r], kpe=x["kv"][:, j, r:])
            if i:
                keys.add(layer, k=x["keys"][:, j])
                picks.append(None)
                if selects(keys):
                    picks[j] = keys.read(layer, x["index_q"][:, j], weights=x["weights"][:, j])
        for j, layer in enumerate(LOOP_LAYERS):
            bank_b = add_read(swa, layer, x["q2"][:, j], ckv=x["swa"][:, j, :r], kpe=x["swa"][:, j, r:],
                              q_pe=x["q2_pe"][:, j], return_lse=True)
            bank_a = kv.read(layer, x["q2"][:, j], q_pe=x["q2_pe"][:, j], selected=picks[j], return_lse=True)
            out.append(merge_mla_banks(*bank_a, *bank_b))
        return out

    def record(self, rows, x, kept: dict[str, int] | None = None) -> None:
        """Append the step's entries to the log, or each row's first ``kept``."""
        start = 0
        for rid, n in rows:
            if isinstance(rid, int):
                continue
            end = start + (n if kept is None else kept[rid])
            for name, log in self.log[rid].items():
                self.log[rid][name] = torch.cat([log, x[name][start:end].float()])
            start += n

    def step(self, rows: list[tuple[str, int]], walk: str = "decode") -> tuple[torch.Tensor, torch.Tensor]:
        """One eager step: ``(got, expected)``, [tokens, loop layers, heads, rank]."""
        x = self.draw(rows)
        step = self.begin(rows, walk)
        out = self.forward({name: t.to(self.device) for name, t in x.items()})
        self.end(step)
        self.record(rows, x)
        return torch.stack(out, 1).float().cpu(), self.expected(rows, x)

    def expected(self, rows, x, window: int | None = None, once: bool = False) -> torch.Tensor:
        """The step's outputs from the log, which already holds its entries. ``window`` and ``once`` make the
        controls: another window, and a position both banks hold attended in the first alone."""
        window, out, sizes, t = window or self.g.window, [], [], 0
        for rid, n in rows:
            if isinstance(rid, int):
                continue  # padding, after the step's rows
            total = self.log[rid]["kv"].shape[0]
            for pos in range(total - n, total):
                values, magnitudes = zip(*(
                    self._attend(rid, x, t, j, pos, window, once) for j in range(len(LOOP_LAYERS))), strict=True)
                out.append(torch.stack(values))
                sizes.append(torch.stack(magnitudes))
                t += 1
        self.magnitude = torch.stack(sizes)
        return torch.stack(out)

    def bf16_error(self, got: torch.Tensor, want: torch.Tensor) -> float:
        """The largest error of ``got`` against ``want``, the last `expected`, over what bf16 allows its element. The
        kernels round three times on the way, by 2 ** -8 of the value at most: the softmax weights, each bank's output
        and the merge. 1 is every rounding at its worst and all of one sign."""
        return ((got - want).abs() / (3 * 2 ** -8 * self.magnitude + 1e-5)).max().item()

    def picks(self, rid, x, t, j, pos) -> list[int]:
        """The positions query ``t`` at ``pos`` picked. Every entry where the step picked none; otherwise its slots',
        each held to be among its ``topk`` best keys, or a rounding away from the last of them."""
        slots, k = self.picked[j], self.g.topk
        if slots is None:
            assert pos < k, f"a query at {pos} attended every entry, past the {k} it picks"
            return list(range(pos + 1))
        pages = {page: i for i, page in enumerate(self.resources["kv"]._streams[rid]["main"].page_indices)}
        where = [divmod(slot, self.page) for slot in slots[t].tolist() if slot >= 0]
        picked = [pages[page] * self.page + offset for page, offset in where]
        dots = torch.einsum("hd,sd->hs", x["index_q"][t, j].float(), self.log[rid]["keys"][:pos + 1, j]).relu()
        scores = x["weights"][t, j].float() @ dots
        assert len(set(picked)) == len(picked) == min(k, pos + 1) and max(picked) <= pos
        assert scores[picked].min() >= scores.topk(len(picked)).values[-1] - 1e-4
        return picked

    def _attend(self, rid, x, t, j, pos, window, once) -> tuple[torch.Tensor, torch.Tensor]:
        log = self.log[rid]
        picked, seen = self.picks(rid, x, t, j, pos), range(max(0, pos - window + 1), pos + 1)
        if once:
            seen = sorted(set(seen) - set(picked))
        keys = torch.cat([log["kv"][picked, j], log["swa"][list(seen), j]]).double()
        query = torch.cat([x["q2"][t, j], x["q2_pe"][t, j]], -1).double()
        weights, values = ((query @ keys.T) * SCALE).softmax(-1), keys[:, :self.g.rank]
        return (weights @ values).float(), (weights @ values.abs()).float()

    def swa_stream(self, rid: str):
        return self.resources["swa"]._streams[rid]["main"]
