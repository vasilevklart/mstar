"""The kernel-op registry: tables of tuned configs, the once-per-shape lookup, and the sweep that
writes them (mstar/kernels, benchmark/kernels)."""

from __future__ import annotations

import itertools
import json
import math

import pytest
import torch

from mstar.kernels import Choice, DeviceKey, Impl, KernelOp, Tolerance, registry, table
from mstar.kernels.table import TABLE_DIR, TableEntry, file_stem, find_entries, parse_table, write_entry

PROV = {"device": "Test GPU", "date": "2026-10-30", "harness": "test"}
GPU = torch.device("cuda", 0)


def _table(op: str, *entries: dict) -> dict:
    return {"format": 2, "op": op, "entries": list(entries)}


def _entry(shape=None, rows=None, dtype="bfloat16", **extra) -> dict:
    return {"dtype": dtype, "shape": shape or {"N": 64, "K": 32}, "provenance": dict(PROV),
            "rows": rows or {"1": {"impl": "fast", "config": {"x": 1}}, "*": {"impl": "big"}}, **extra}


def _write(directory, op, stem, data) -> None:
    path = directory / op / f"{stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(table.TABLES_ENV, raising=False)
    registry.reset_lookups()
    yield
    registry.reset_lookups()


@pytest.fixture
def on_gpu(tmp_path, monkeypatch):
    """Lookups on a fake GPU named "Test GPU" (sm_00), reading tables from tmp_path only."""
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    monkeypatch.setattr(table, "TABLE_DIR", tmp_path / "package")
    monkeypatch.setattr(registry, "_device", lambda device: GPU)
    monkeypatch.setattr(registry, "device_key", lambda device: DeviceKey("Test GPU", "sm_00"))
    registry.reset_lookups()
    return tmp_path


def _op(name="test_op") -> KernelOp:
    return KernelOp(name=name, shape=("N", "K"), bucket="M",
                    impls=(Impl("fast", tolerance=Tolerance(2**-6)), Impl("big", tolerance=Tolerance(2**-3))))


SHAPE = {"N": 64, "K": 32}


# --- tables ------------------------------------------------------------------------------------

def test_rows_name_their_implementation_and_star_sorts_last():
    (entry,) = parse_table(_table("op", _entry(rows={
        "*": {"impl": "big"}, "16": {"impl": "fast", "config": {"x": 16}}, "2": {"impl": "fast"}})), "op", "t")
    assert entry.buckets() == (2, 16, None)
    assert entry.rows[0][1] == Choice("fast") and dict(entry.rows[1][1].config) == {"x": 16}
    assert entry.impls() == ("fast", "big")


@pytest.mark.parametrize("bad, match", [
    ({"format": 1, "op": "op", "entries": []}, "format"),
    (_table("other", _entry()), "for op 'other'"),
    (_table("op", _entry(rows={"one": {"impl": "fast"}})), "rows key"),
    (_table("op", _entry(rows={"1": {"x": 1}})), "naming its 'impl'"),
    (_table("op", _entry(rows={"1": {"impl": "fast", "config": [1]}})), "'config' must be an object"),
    (_table("op", _entry(rows={"1": {"impl": "fast", "tiles": {}}})), "unknown keys"),
    (_table("op", _entry(rows={"1": {"impl": "fast", "pinned": True}})), "'pinned' must say why"),
    (_table("op", _entry(rows={"1": {"impl": "fast", "pinned": " "}})), "'pinned' must say why"),
    (_table("op", _entry(backend="triton")), "unknown keys"),
    (_table("op", _entry(shape={"N": "8"})), "integers"),
    (_table("op", _entry(dtype="bf17")), "torch dtype"),
    (_table("op", _entry(), _entry()), "second entry"),
    (_table("op", {**_entry(), "provenance": {"device": "x"}}), "provenance lacks"),
    (_table("op", _entry(measured={"1": {"us": "fast"}})), "map names to numbers"),
])
def test_malformed_tables_are_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        parse_table(bad, "op", "t")


def test_lookup_order_extra_dirs_then_package_and_gpu_then_arch(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    dev = DeviceKey("Test GPU", "sm_00")
    shape = (("K", 32), ("N", 64))

    def rows(label):
        return {"*": {"impl": "fast", "config": {"from": label}}}

    _write(second, "op", "Test_GPU", _table("op", _entry(rows=rows("b-gpu"))))
    _write(first, "op", "sm_00", _table("op", _entry(rows=rows("a-arch"))))
    _write(first, "op", "Test_GPU", _table("op", _entry(rows=rows("a-gpu"))))
    found = [e.rows[0][1].config["from"] for e in find_entries("op", dev, "bfloat16", shape, (first, second))]
    assert found == ["a-gpu", "a-arch", "b-gpu"]
    # dtype and every shape key must match
    assert not list(find_entries("op", dev, "float16", shape, (first, second)))
    assert not list(find_entries("op", dev, "bfloat16", (("K", 32), ("N", 65)), (first, second)))


def test_table_dirs_put_the_env_dirs_first(tmp_path, monkeypatch):
    monkeypatch.setenv(table.TABLES_ENV, f"{tmp_path / 'x'}:{tmp_path / 'y'}")
    assert table.table_dirs() == (tmp_path / "x", tmp_path / "y", TABLE_DIR)


def test_write_entry_replaces_its_shape_and_keeps_the_rest(tmp_path):
    path = tmp_path / "op" / "Test_GPU.json"

    def entry(k, x):
        return TableEntry(op="op", dtype="bfloat16", shape=(("K", k), ("N", 64)), provenance=PROV, source="",
                          rows=((2, Choice("fast", {"x": x})), (None, Choice("big"))),
                          measured={2: {"us": 2.0, "default_us": 3.0}})

    write_entry(path, entry(64, 1))
    write_entry(path, entry(32, 2))
    write_entry(path, entry(64, 3))
    entries = parse_table(json.loads(path.read_text()), "op", str(path))
    assert [(dict(e.shape)["K"], e.rows[0][1].config["x"]) for e in entries] == [(32, 2), (64, 3)]
    assert entries[0].measured == {2: {"us": 2.0, "default_us": 3.0}}
    assert entries[0].rows[1] == (None, Choice("big"))
    # one line per row, so a re-sweep diffs bucket by bucket
    assert sum('"2": {"impl"' in line for line in path.read_text().splitlines()) == 2


def test_a_pinned_row_keeps_its_reason_outside_its_config_through_a_write(tmp_path):
    """The reason is the row's: the implementation's config never carries it, and a rewritten
    table keeps it."""
    why = "served slower than it timed"
    (entry,) = parse_table(_table("op", _entry(rows={
        "1": {"impl": "fast", "config": {"x": 1}, "pinned": why}, "*": {"impl": "big"}})), "op", "t")
    assert [(c.pinned, None if c.config is None else dict(c.config)) for _, c in entry.rows] == [(why, {"x": 1}),
                                                                                              (None, None)]
    path = tmp_path / "op" / "Test_GPU.json"
    write_entry(path, entry)
    assert parse_table(json.loads(path.read_text()), "op", str(path))[0].rows == entry.rows


# --- ops and their rows --------------------------------------------------------------------------

def test_an_op_names_distinct_implementations():
    with pytest.raises(ValueError, match="distinct names"):
        KernelOp(name="x", shape=("N",), bucket="M", impls=(Impl("a"), Impl("a")))
    with pytest.raises(ValueError, match="distinct names"):
        KernelOp(name="x", shape=("N",), bucket="M", impls=())
    op = _op()
    with pytest.raises(ValueError, match="keyed by"):
        op.shape_key({"N": 64})
    assert op.format_shape({"K": 32, "N": 64}) == "N=64,K=32"
    with pytest.raises(KeyError, match="no implementation"):
        op.impl("cuda")


def _rows(*pairs):
    return tuple((key, Choice(name)) for key, name in pairs)


def test_rows_take_counts_up_to_their_key_and_star_the_rest():
    op = _op()
    rows = _rows((2, "fast"), (512, "big"), (None, "fast"))
    assert registry.row_bounds(rows) == (2, 512)
    assert [op.row_for(rows, m).impl for m in (0, 1, 2, 3, 512, 513, 10**6)] == \
        ["fast", "fast", "fast", "big", "big", "fast", "fast"]


@pytest.mark.parametrize("rows, match", [
    ((), "at least one row"),
    (_rows((2, "fast"), (None, "nope")), "no implementation"),
    # a numeric last row would take every larger count, measured or not
    (_rows((2, "fast"), (64, "big")), "must be '\\*'"),
    (_rows((None, "fast"), (2, "big")), "must be '\\*'"),
    (_rows((2, "fast"), (2, "big"), (None, "big")), "ascend"),
    (_rows((8, "fast"), (2, "big"), (None, "big")), "ascend"),
])
def test_rows_must_end_with_star_and_ascend(rows, match):
    with pytest.raises((ValueError, KeyError), match=match):
        _op().check_rows(rows, "t")


def test_an_op_without_a_bucket_has_one_star_row():
    op = KernelOp(name="x", shape=("N",), bucket=None, impls=(Impl("a"),))
    op.check_rows(_rows((None, "a")), "t")
    with pytest.raises(ValueError, match="only row"):
        op.check_rows(_rows((2, "a"), (None, "a")), "t")


# --- lookup -----------------------------------------------------------------------------------

def test_lookup_takes_the_gpu_table_then_the_arch_table(on_gpu, caplog):
    op = _op()
    with caplog.at_level("INFO", logger="mstar.kernels.registry"):
        assert op.lookup(torch.bfloat16, SHAPE) is None
    assert "python -m benchmark.kernels.sweep test_op --dtype bfloat16 --shape N=64,K=32" in caplog.text
    registry.reset_lookups()
    _write(on_gpu, "test_op", "sm_00", _table("test_op", _entry(rows={"*": {"impl": "big"}})))
    assert op.lookup(torch.bfloat16, SHAPE).rows == ((None, Choice("big")),)
    _write(on_gpu, "test_op", "Test_GPU", _table("test_op", _entry(rows={
        "2": {"impl": "fast", "config": {"x": 1}}, "*": {"impl": "big"}})))
    # looked up once per process: the GPU's table is not seen until a reset
    assert op.lookup(torch.bfloat16, SHAPE).rows == ((None, Choice("big")),)
    registry.reset_lookups()
    entry = op.lookup(torch.bfloat16, SHAPE)
    assert entry.source.endswith("Test_GPU.json")
    assert [op.row_for(entry.rows, m) for m in (2, 3)] == [Choice("fast", {"x": 1}), Choice("big")]


@pytest.mark.parametrize("rows, error, match", [
    ({"*": {"impl": "fastest"}}, KeyError, "no implementation 'fastest'"),
    ({"2": {"impl": "fast"}, "512": {"impl": "big"}}, ValueError, "must be '\\*'"),
])
def test_a_table_the_op_cant_read_raises_at_lookup(on_gpu, rows, error, match):
    _write(on_gpu, "test_op", "Test_GPU", _table("test_op", _entry(rows=rows)))
    with pytest.raises(error, match=match):
        _op().lookup(torch.bfloat16, SHAPE)


def test_lookup_off_gpu_finds_nothing():
    assert _op().lookup(torch.bfloat16, SHAPE, torch.device("cpu")) is None


def test_ops_register_once_by_name():
    assert registry.get_op("moe_gemm").shape == ("E", "N", "K", "top_k")
    assert {"moe_gemm", "moe_decode"} <= set(registry.op_names())
    op = _op(name="test_registered")
    registry.register(op)
    assert registry.register(op) is op
    with pytest.raises(ValueError, match="already registered"):
        registry.register(KernelOp(name="test_registered", shape=("E",), bucket=None, impls=(Impl("a"),)))
    with pytest.raises(KeyError, match="no kernel op"):
        registry.get_op("nope")


def test_tolerance_is_relative_to_the_references_largest_value():
    ref = torch.tensor([1.0, -4.0, 0.5])
    tol = Tolerance(2**-3)
    assert tol.error(ref, ref) == 0.0
    assert tol.error(ref + 0.25, ref) == pytest.approx(0.5)  # 0.25 of an allowed 0.5
    assert tol.error(ref + 1.0, ref) > 1.0
    assert math.isinf(tol.error(torch.tensor([1.0, float("nan"), 0.5]), ref))
    assert math.isinf(tol.error(ref[:2], ref))


# --- the sweep's choices -------------------------------------------------------------------

def test_a_bucket_keeps_its_current_row_unless_the_best_beats_it_by_min_gain():
    from benchmark.kernels.sweep import BucketResult, pick_row

    def result(current_us, best_us):
        return BucketResult(bucket=4, current=Choice("fast"), current_us=current_us, default_us=9.0,
                            best=None if math.isnan(best_us) else Choice("big"), best_us=best_us)

    assert pick_row(result(10.0, 9.9), 0.02)[0] == Choice("fast")
    assert pick_row(result(10.0, 9.0), 0.02)[0] == Choice("big")
    assert pick_row(result(10.0, math.nan), 0.02)[0] == Choice("fast")
    # what runs now failed the reference check, so the best replaces it whatever min_gain says
    assert pick_row(result(math.nan, 20.0), 10.0)[0] == Choice("big")
    assert pick_row(result(math.nan, math.nan), 0.02) is None


def test_a_pinned_row_keeps_its_bucket_unless_it_fails_the_reference_check():
    """However much faster the best candidate times. A pinned row that fails the check loses its
    bucket like any other (and the sweep then writes nothing)."""
    from benchmark.kernels.sweep import BucketResult, pick_row

    pinned = Choice("fast", {"x": 1}, "served slower than it timed")

    def result(current_us):
        return BucketResult(bucket=4, current=pinned, current_us=current_us, default_us=9.0,
                            best=Choice("big"), best_us=1.0)

    assert pick_row(result(10.0), 0.02) == (pinned, 10.0)
    assert pick_row(result(math.nan), 0.02) == (Choice("big"), 1.0)


def test_winners_become_rows_ending_with_star():
    """A run of equal winners is one row keyed by its largest bucket; counts past the last bucket
    take the last winner."""
    from benchmark.kernels.sweep import assemble_rows

    fast1, fast2, big = Choice("fast", {"x": 1}), Choice("fast", {"x": 2}), Choice("big")
    chosen = [(1, fast1), (2, fast2), (3, big), (8, big), (512, big), (1024, fast1), (2048, fast1)]
    rows = assemble_rows(chosen)
    assert rows == ((1, fast1), (2, fast2), (512, big), (None, fast1))
    _op().check_rows(rows, "t")


def test_a_moe_gemm_row_launches_the_tiles_it_was_written_from():
    """The sweep writes a (gate/up, down) pair as one row and launches a row as that pair again,
    the way fused_experts reads it."""
    pytest.importorskip("triton")
    from benchmark.kernels.moe_gemm import MoeGemmSweep, as_row
    from mstar.utils.fused_moe import kernels

    up = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4}
    down = {**up, "BLOCK_SIZE_N": 64, "num_warps": 8}
    row = as_row(up, down)
    assert row.config["down"] == {"BLOCK_SIZE_N": 64, "num_warps": 8}
    assert MoeGemmSweep.__new__(MoeGemmSweep).tiles(row) == (up, down)
    default = kernels.get_default_config(4, 8, 64, 32, 2)
    assert MoeGemmSweep.__new__(MoeGemmSweep).tiles(as_row(default, default)) == (default, default)
    entry = TableEntry(op="moe_gemm", dtype="bfloat16", shape=(), provenance=PROV, source="t",
                       rows=((None, row),))
    assert kernels._entry_tiles(entry) == ((), ((tuple(up.items()), tuple(down.items())),))


@pytest.mark.parametrize("dropped", [(), ("kpack",)], ids=["torch>=2.12", "torch<2.12"])
@pytest.mark.parametrize("m", [1, 64, 512, 4096])
def test_the_moe_gemm_sweep_searches_amd_tiles_at_two_stages_and_their_hip_options(m, dropped, monkeypatch):
    """On AMD GPUs the tiles run at two stages on one to eight warps, and each tile's HIP variants
    keep matrix_instr_nonkdim within its row and column blocks. Left to itself, the sweep searches
    the space of the platform it runs on. An option every launch drops isn't searched."""
    pytest.importorskip("triton")
    from benchmark.kernels.moe_gemm import AMD_OPTIONS, amd_variants, candidates
    from mstar import platforms
    from mstar.utils.fused_moe import kernels

    monkeypatch.setattr(kernels, "DROPPED_HIP_OPTIONS", dropped)

    amd = list(candidates(m, 8, amd=True))
    nvidia = list(candidates(m, 8, amd=False))
    assert amd and {c["num_stages"] for c in amd} == {2}
    assert {c["num_warps"] for c in amd} == {1, 2, 4, 8}
    # NVIDIA's search is main's: four warps or eight, two to five stages at decode sizes, two to four above
    assert {c["num_warps"] for c in nvidia} == {4, 8}
    assert {c["num_stages"] for c in nvidia} == ({2, 3, 4, 5} if m <= 128 else {2, 3, 4})
    quick = list(candidates(m, 8, quick=True, amd=False))
    assert quick and all(c["num_warps"] == 4 and c["num_stages"] > 2 for c in quick)
    # the platform is set here, so the test reads the same on an AMD GPU as on NVIDIA or CPU
    for platform, space in ((platforms.RocmPlatform(), amd), (platforms.CudaPlatform(), nvidia)):
        monkeypatch.setattr(platforms, "resolve_platform", lambda platform=platform: platform)
        assert list(candidates(m, 8)) == space
    searched = [name for name in AMD_OPTIONS if name not in dropped]
    for cfg in amd[:: max(1, len(amd) // 20)]:
        variants = list(amd_variants(cfg))
        assert variants and all(v.keys() == cfg.keys() | set(searched) and v.items() >= cfg.items() for v in variants)
        nonk = [k for k in AMD_OPTIONS["matrix_instr_nonkdim"] if k <= min(cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"])]
        assert sorted(tuple(v[name] for name in searched) for v in variants) == sorted(
            itertools.product(*(nonk if name == "matrix_instr_nonkdim" else AMD_OPTIONS[name] for name in searched)))


def test_on_amd_the_best_moe_gemm_candidate_takes_hip_options_timed_for_each_gemm(monkeypatch):
    """On AMD GPUs the plain tiles only seed the HIP-option sweep: the best candidate's gate/up
    and its down each carry options that were timed for that GEMM, even when a plain tile is the
    fastest down. Otherwise the down would inherit the gate/up's options, which nobody timed for
    it. Whether the best replaces what runs now is pick_row's call. The GPU work is faked on CPU:
    a plain tile times fastest, then the variant with each GEMM's own waves_per_eu (2 for
    gate/up, 0 for down)."""
    pytest.importorskip("triton")
    from benchmark.kernels import moe_gemm
    from mstar import platforms

    rocm = platforms.RocmPlatform()
    monkeypatch.setattr(platforms, "resolve_platform", lambda *args, **kwargs: rocm)
    launched, timed = [], {"up": [], "down": []}

    def launch(*, C, config, mul_routed_weight, **kwargs):
        C.zero_()
        launched.append(("down" if mul_routed_weight else "up", dict(config)))

    def time_graph(fn, replays=10):
        fn()
        gemm, cfg = launched[-1]
        timed[gemm].append(cfg)
        if "waves_per_eu" not in cfg:
            return 1.0
        return 2.0 if cfg["waves_per_eu"] == {"up": 2, "down": 0}[gemm] else 3.0

    monkeypatch.setattr(moe_gemm, "invoke_fused_moe_kernel", launch)
    monkeypatch.setattr(moe_gemm, "moe_align_block_size", lambda ids, bm, e: (ids, ids, ids))
    monkeypatch.setattr(moe_gemm, "time_graph", time_graph)
    sweep = moe_gemm.MoeGemmSweep({"E": 4, "N": 64, "K": 32, "top_k": 2}, torch.bfloat16, torch.device("cpu"),
                                  quick=True)
    result = sweep.run_bucket(512, None)

    up, down = sweep.tiles(result.best)
    assert tuple(moe_gemm.AMD_OPTIONS) == moe_gemm.kernels.HIP_OPTIONS  # the options a launch carries
    searched = set(moe_gemm.AMD_OPTIONS) - set(moe_gemm.kernels.DROPPED_HIP_OPTIONS)
    assert searched <= set(up) and searched <= set(down)
    assert (up["waves_per_eu"], down["waves_per_eu"]) == (2, 0)
    assert up in timed["up"] and down in timed["down"]


# --- the sweep end to end, its GPU work faked: what it writes, and what it refuses to ---------

def _won(m, best):
    """A sweep plugin's ``run_bucket`` result whose winner is ``best``."""
    from benchmark.kernels.sweep import BucketResult

    return BucketResult(bucket=m, current=GROUPED, current_us=math.nan, default_us=math.nan,
                        best=best, best_us=1.0)


def _pair(bj):
    return Choice("triton", {"path": "pair", "gate_up": {"bj": bj}, "down": {"bn": 16}, "router": {"bk": 7}})


GROUPED = Choice("triton", {"path": "grouped", "router": {"bk": 7}})
PINNED_GROUPED = Choice("triton", GROUPED.config, "the grouped kernels served faster here")


@pytest.fixture
def fake_moe_decode_sweep(on_gpu, monkeypatch):
    """benchmark.kernels.sweep.sweep over the real moe_decode op and its plugin's row assembly and
    check, with canned winners in place of the GPU timings."""
    pytest.importorskip("triton")
    from benchmark.kernels import moe_decode as plugin
    from benchmark.kernels import sweep as sweep_mod
    from mstar.utils.fused_moe import decode

    winners = {}

    class Sweep(plugin.MoeDecodeSweep):
        def __init__(self, shape, dtype, device, quick=False):
            self.builtin = decode._H200

        def run_bucket(self, m, current):
            return _won(m, winners[m])

    monkeypatch.setattr(sweep_mod, "_sweeper", lambda op: Sweep)
    monkeypatch.setattr(sweep_mod, "device_key", lambda device: DeviceKey("Test GPU", "sm_00"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def run(chosen):
        winners.clear()
        winners.update(chosen)
        return sweep_mod.sweep("moe_decode", {"H": 64, "E": 8, "I": 32, "K": 2}, torch.float8_e4m3fn,
                               sorted(chosen), quick=True, note=None, out_dir=on_gpu / "out", report=[],
                               min_gain=0.02)

    return run, on_gpu / "out" / "moe_decode" / "Test_GPU.json", decode


def test_the_moe_decode_sweep_writes_per_pair_rows_then_the_grouped_star_row(fake_moe_decode_sweep, capsys):
    run, path, decode = fake_moe_decode_sweep
    # per-pair to 3 tokens (two tilings), grouped from 4; a per-pair win past that runs grouped
    assert run({1: _pair(8), 2: _pair(16), 3: _pair(16), 4: GROUPED, 5: _pair(8), 6: GROUPED})
    assert "buckets [5]: per-pair won after the grouped kernels took over at 4" in capsys.readouterr().out
    (entry,) = parse_table(json.loads(path.read_text()), "moe_decode", str(path))
    assert [(key, choice.config["path"]) for key, choice in entry.rows] == [(1, "pair"), (3, "pair"), (None, "grouped")]
    # every row carries the built-in router config, which the sweep doesn't time
    assert {json.dumps(dict(c.config["router"])) for _, c in entry.rows} == {json.dumps(decode._H200.router)}
    tuning = decode._from_entry(entry)
    assert tuning.pair_max_tokens == 3 and decode._tiles(2, tuning)[0] == {"bj": 16}


@pytest.mark.parametrize("winners, match", [
    ({1: _pair(8), 2: _pair(8), 4: _pair(16), 8: _pair(16)}, "grouped kernels won none"),
    ({1: GROUPED, 2: GROUPED}, "won the smallest bucket"),
    ({1: _pair(8), 4: GROUPED, 5: Choice("triton", _pair(16).config, "served slower than it timed"), 8: GROUPED},
     'below the pinned rows at [5], so the "*" row would take their counts'),
    # a pinned grouped "*" row whose crossover an unpinned grouped win moved below it
    ({1: _pair(8), 4: GROUPED, 8: PINNED_GROUPED}, 'below the pinned rows at [8], so the "*" row would take'),
])
def test_the_moe_decode_sweep_refuses_rows_the_kernels_would_refuse(fake_moe_decode_sweep, capsys, winners, match):
    """Without a grouped winner the crossover is unknown, and an entry the kernels refuse at their
    first call is not written. Nor is one whose grouped "*" row would take a pinned row's counts,
    which would drop the pin or move it."""
    run, path, _ = fake_moe_decode_sweep
    assert not run(winners)
    assert match in capsys.readouterr().out
    assert not path.exists()


def test_the_moe_decode_sweep_writes_a_pinned_grouped_row_back_as_the_star_row(fake_moe_decode_sweep):
    """A pinned grouped "*" row, pinned from where the grouped kernels take over, is written back
    pinned: it keeps the counts it takes."""
    run, path, _ = fake_moe_decode_sweep
    assert run({1: _pair(8), 4: PINNED_GROUPED, 8: PINNED_GROUPED})
    (entry,) = parse_table(json.loads(path.read_text()), "moe_decode", str(path))
    assert [(key, choice.config["path"], choice.pinned) for key, choice in entry.rows] == [
        (1, "pair", None), (None, "grouped", PINNED_GROUPED.pinned)]


MOE_SHAPE = {"E": 8, "N": 64, "K": 32, "top_k": 2}
PREFILL_TILE = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
FASTER_TILE = {**PREFILL_TILE, "BLOCK_SIZE_M": 32}


@pytest.fixture
def fake_moe_gemm_sweep(on_gpu, monkeypatch):
    """benchmark.kernels.sweep.sweep over the real moe_gemm op on a GPU the sweep knows by ``name``:
    what runs now is the "Test GPU" table's row (PREFILL_TILE without one), as on a GPU, and every
    bucket's best candidate, FASTER_TILE, times twice as fast as it. At the ``failing`` buckets no
    choice passes the reference check; at the ``current_failing`` ones only what runs now fails it.
    ``run`` records the buckets swept in ``swept``."""
    pytest.importorskip("triton")
    from benchmark.kernels import moe_gemm
    from benchmark.kernels import sweep as sweep_mod

    failing, current_failing, swept = set(), set(), []

    class Sweep(moe_gemm.MoeGemmSweep):
        def __init__(self, shape, dtype, device, quick=False):
            pass

        def run_bucket(self, m, current):
            swept.append(m)
            current = current or Choice("triton", PREFILL_TILE)
            if m in failing:
                return sweep_mod.BucketResult(bucket=m, current=current, current_us=math.nan, default_us=math.nan,
                                              best=None, best_us=math.nan)
            current_us = math.nan if m in current_failing else 2.0
            return sweep_mod.BucketResult(bucket=m, current=current, current_us=current_us,
                                          default_us=2.0, best=Choice("triton", FASTER_TILE), best_us=1.0)

    monkeypatch.setattr(sweep_mod, "_sweeper", lambda op: Sweep)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def run(name="Test GPU", arch=False, fresh=False, buckets=(256, 512), fail=(), current_fail=()):
        failing.clear()
        failing.update(fail)
        current_failing.clear()
        current_failing.update(current_fail)
        swept.clear()
        monkeypatch.setattr(sweep_mod, "device_key", lambda device: DeviceKey(name, "gfx942"))
        return sweep_mod.sweep("moe_gemm", MOE_SHAPE, torch.bfloat16, list(buckets), quick=True, note=None,
                               out_dir=on_gpu / "out", report=[], min_gain=0.02, fresh=fresh, arch=arch)

    run.swept = swept

    return run, on_gpu / "out" / "moe_gemm"


def _written(out):
    path = out / "Test_GPU.json"
    (entry,) = parse_table(json.loads(path.read_text()), "moe_gemm", str(path))
    return entry, [(key, dict(c.config), c.pinned) for key, c in entry.rows]


def test_a_re_sweep_writes_a_pinned_row_back_pinned(fake_moe_gemm_sweep, on_gpu, capsys):
    """The sweep reads what runs now from the table and keeps a pinned row however much faster
    the best candidate times; the other buckets take the best."""
    run, out = fake_moe_gemm_sweep
    why = "served slower than it timed"
    _write(on_gpu, "moe_gemm", "Test_GPU", _table("moe_gemm", _entry(shape=MOE_SHAPE, rows={
        "256": {"impl": "triton", "config": PREFILL_TILE},
        "*": {"impl": "triton", "config": PREFILL_TILE, "pinned": why}})))
    assert run()
    assert f"(pinned: {why})" in capsys.readouterr().out
    assert _written(out)[1] == [(256, FASTER_TILE, None), (None, PREFILL_TILE, why)]


def test_a_re_sweep_keeps_the_counts_a_pinned_row_takes(fake_moe_gemm_sweep, on_gpu):
    """A pinned row keyed between two of the sweep's buckets keeps its key: swept at only the
    buckets, its counts would go to the rows around it. The recorded command still names the
    buckets asked for, which with the table pick the pinned key again."""
    run, out = fake_moe_gemm_sweep
    why = "served slower than it timed"
    _write(on_gpu, "moe_gemm", "Test_GPU", _table("moe_gemm", _entry(shape=MOE_SHAPE, rows={
        "256": {"impl": "triton", "config": PREFILL_TILE},
        "384": {"impl": "triton", "config": PREFILL_TILE, "pinned": why},
        "*": {"impl": "triton", "config": PREFILL_TILE}})))
    assert run()
    entry, rows = _written(out)
    assert rows == [(256, FASTER_TILE, None), (384, PREFILL_TILE, why), (None, FASTER_TILE, None)]
    assert entry.provenance["harness"].endswith(" --buckets 256,512 --quick")


def _pinned_counts(rows, top=2000):
    op = registry.get_op("moe_gemm")
    return [m for m in range(1, top) if op.row_for(rows, m).pinned]


@pytest.mark.parametrize(("table_rows", "buckets", "added", "ends"), [
    # the shipped MI325X tables' pin: 385-768. The default buckets pass it, and add its lower end
    ({"256": False, "384": False, "768": True, "1536": False, "*": False}, (256, 512, 1024, 2048), [384, 768],
     (384, 768)),
    # a sweep ending inside the pinned interval adds a count past it, so it doesn't become "*": one
    # past its key before a "*" row, the next row's key before a numbered one
    ({"256": False, "384": False, "768": True, "*": False}, (256, 512), [384, 768, 769], (384, 768)),
    ({"256": False, "768": True, "1536": False, "*": False}, (256, 512), [768, 1536], (256, 768)),
    # a pinned "*" past every asked count
    ({"256": False, "*": True}, (128, 256), [257], (256, None)),
    # a pinned first row, swept below and past it
    ({"4": True, "16": False, "*": False}, (1, 8, 32), [4], (0, 4)),
])
def test_a_re_sweep_keeps_both_ends_of_each_pinned_interval(fake_moe_gemm_sweep, on_gpu, table_rows, buckets,
                                                           added, ends):
    """A pinned row takes exactly the counts it took, whichever buckets the sweep is asked for:
    the counts on either side of each end read the rows they read before."""
    run, out = fake_moe_gemm_sweep
    why = "served slower than it timed"
    _write(on_gpu, "moe_gemm", "Test_GPU", _table("moe_gemm", _entry(shape=MOE_SHAPE, rows={
        key: {"impl": "triton", "config": PREFILL_TILE, **({"pinned": why} if pinned else {})}
        for key, pinned in table_rows.items()})))
    (before,) = parse_table(json.loads((on_gpu / "moe_gemm" / "Test_GPU.json").read_text()), "moe_gemm", "t")
    assert run(buckets=buckets)
    assert sorted(run.swept) == sorted({*buckets, *added})
    entry, _ = _written(out)
    assert _pinned_counts(entry.rows) == _pinned_counts(before.rows)
    op = registry.get_op("moe_gemm")
    low, high = ends
    assert (low == 0 or not op.row_for(entry.rows, low).pinned) and op.row_for(entry.rows, low + 1).pinned
    if high is not None:
        assert op.row_for(entry.rows, high).pinned and not op.row_for(entry.rows, high + 1).pinned


def test_a_sweep_writes_nothing_when_no_choice_passes_at_a_bucket(fake_moe_gemm_sweep, on_gpu, capsys):
    """Written, the rows around that bucket would take its counts: here the pinned row, which
    failed there with every candidate, from passing at its key."""
    run, out = fake_moe_gemm_sweep
    _write(on_gpu, "moe_gemm", "Test_GPU", _table("moe_gemm", _entry(shape=MOE_SHAPE, rows={
        "256": {"impl": "triton", "config": PREFILL_TILE},
        "768": {"impl": "triton", "config": PREFILL_TILE, "pinned": "served slower than it timed"},
        "*": {"impl": "triton", "config": PREFILL_TILE}})))
    assert not run(buckets=(256, 512, 1024), fail={512})
    assert "no choice passed the reference check at [512]" in capsys.readouterr().out
    assert not out.exists()


def test_a_sweep_writes_nothing_when_a_pinned_row_fails_at_a_bucket_it_covers(fake_moe_gemm_sweep, on_gpu, capsys):
    """The pin (385-768) fails at 512 while another candidate passes there. Written, 385-512 would
    take that candidate and the pin 513-768, from passing at its key: counts next to its failure
    that nothing checked."""
    run, out = fake_moe_gemm_sweep
    _write(on_gpu, "moe_gemm", "Test_GPU", _table("moe_gemm", _entry(shape=MOE_SHAPE, rows={
        "256": {"impl": "triton", "config": PREFILL_TILE},
        "384": {"impl": "triton", "config": PREFILL_TILE},
        "768": {"impl": "triton", "config": PREFILL_TILE, "pinned": "served slower than it timed"},
        "*": {"impl": "triton", "config": PREFILL_TILE}})))
    assert not run(buckets=(256, 512, 1024), current_fail={512})
    assert 768 in run.swept
    printed = capsys.readouterr().out
    assert "# 512: the pinned row failed the reference check or didn't run" in printed
    assert "# not written: a pinned row failed the reference check or didn't run at [512]" in printed
    assert not out.exists()


def test_a_fresh_sweep_reads_no_pins_and_its_command_says_fresh(fake_moe_gemm_sweep, on_gpu):
    """Re-running the recorded command must sweep the way this entry was swept: a fresh one
    starts from the built-in config again."""
    run, out = fake_moe_gemm_sweep
    _write(on_gpu, "moe_gemm", "Test_GPU", _table("moe_gemm", _entry(shape=MOE_SHAPE, rows={
        "*": {"impl": "triton", "config": PREFILL_TILE, "pinned": "served slower than it timed"}})))
    assert run(fresh=True)
    entry, rows = _written(out)
    assert rows == [(None, FASTER_TILE, None)]
    assert entry.provenance["harness"].endswith(" --buckets 256,512 --quick --fresh")


def test_the_sweep_files_no_table_under_libdrms_name_for_an_amd_gpu_it_cant_name(fake_moe_gemm_sweep):
    """Every AMD GPU libdrm can't name would read it. The architecture's file is still written."""
    from mstar.platforms.interface import AMD_UNNAMED

    run, out = fake_moe_gemm_sweep
    with pytest.raises(SystemExit, match="libdrm can't name this AMD GPU"):
        run(AMD_UNNAMED)
    assert not out.exists()
    assert run(AMD_UNNAMED, arch=True)
    assert [p.name for p in out.iterdir()] == ["gfx942.json"]


# --- the shipped tables and the ops that read them ------------------------------------------

MOE_ROW_KEYS = {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M"}


@pytest.mark.parametrize("path", sorted(TABLE_DIR.glob("*/*.json")), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_shipped_tables_are_well_formed(path, monkeypatch):
    """Every table in the package parses, is filed under its op, keys its entries by that op's
    shape, ends each with a '*' row, and holds configs the op's kernels take on its GPUs."""
    op = registry.get_op(path.parent.name)
    entries = parse_table(json.loads(path.read_text()), op.name, str(path))
    assert entries
    for entry in entries:
        assert {name for name, _ in entry.shape} == set(op.shape)
        op.check_rows(entry.rows, entry.source)
        assert file_stem(entry.provenance["device"]) == path.stem or entry.provenance.get("arch") == path.stem
        if op.name == "moe_gemm":
            from mstar import platforms
            from mstar.utils.fused_moe import kernels

            # an AMD table's HIP options load where its GPUs read it, on ROCm
            vendor = platforms.RocmPlatform if path.stem.startswith(("AMD_", "gfx")) else platforms.CudaPlatform
            monkeypatch.setattr(platforms, "resolve_platform", vendor)
            kernels._entry_tiles(entry)
            for _, choice in entry.rows:
                assert MOE_ROW_KEYS <= set(choice.config)
                down = choice.config.get("down", {})
                assert "BLOCK_SIZE_M" not in down
                assert all(type(v) is int for k, v in {**choice.config, **down}.items() if k != "down")
                # nothing a launch would misread, and no MFMA wider than a GEMM's tile
                up_keys, down_keys = set(choice.config) - {"down"}, set(down)
                assert up_keys | down_keys <= MOE_ROW_KEYS | {"num_warps", "num_stages", *kernels.HIP_OPTIONS}
                for gemm in (choice.config, {**choice.config, **down}):
                    assert gemm.get("matrix_instr_nonkdim", 0) <= min(gemm["BLOCK_SIZE_M"], gemm["BLOCK_SIZE_N"])
        if op.name == "moe_decode":
            pytest.importorskip("triton")
            from mstar.utils.fused_moe import decode

            tuning = decode._from_entry(entry)
            fp8 = entry.dtype == "float8_e4m3fn"
            for tokens in range(1, tuning.pair_max_tokens + 1):
                gate_up, down = decode._tiles(tokens, tuning)
                assert set(gate_up) == ({"bj", "bk", "bjs", "bks", "warps"} if fp8 else {"bj", "bk", "warps"})
                assert set(down) == {"bn", "bc", "warps"}
            assert set(tuning.router or ()) == ({"bk", "splits", "warps"} if fp8 else set())
        if op.name == "fp8_linear":
            for _, choice in entry.rows:
                if choice.impl == "w8a16" and choice.config is not None:
                    assert {"DOT", "BN", "BK", "SPLIT", "STAGES", "num_warps"} <= set(choice.config)


def test_the_moe_decode_sweep_refuses_bf16_experts_and_a_bf16_miss_names_no_sweep(fake_moe_decode_sweep, on_gpu):
    """moe_decode's sweep times the fp8 kernels only, so a bf16 entry is measured end to end: a bf16
    miss names no sweep command to run, and the sweep refuses bf16 rather than write rows for it."""
    from benchmark.kernels import sweep as sweep_mod

    _, written, decode = fake_moe_decode_sweep
    shape = {"H": 64, "E": 8, "I": 32, "K": 2}
    assert decode.MOE_DECODE.sweep_command(torch.bfloat16, shape) is None
    assert decode.MOE_DECODE.sweep_command(torch.float8_e4m3fn, shape) is not None
    with pytest.raises(SystemExit, match="end to end"):
        sweep_mod.sweep("moe_decode", shape, torch.bfloat16, [1], quick=True, note=None,
                        out_dir=on_gpu / "out", report=[], min_gain=0.02)
    assert not written.exists()

# --- moe_decode: fused_moe.decode's tiles from the registry, the built-in table otherwise -----

DECODE_SHAPE = (6144, 256, 256, 8)  # GLM-5.2-FP8's experts at TP8: H, E, I, K


@pytest.fixture
def decode_on(on_gpu, monkeypatch):
    """``fused_moe.decode._tuning`` as it looks up on a GPU of the given name, with the tables
    in tmp_path."""
    pytest.importorskip("triton")
    from mstar.utils.fused_moe import decode

    def on(name: str):
        monkeypatch.setattr(registry, "device_key", lambda device: DeviceKey(name, "sm_90"))
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
        registry.reset_lookups()
        return decode

    yield on
    decode._TUNINGS.clear()


def _decode_row(path, bj=8):
    config = {"path": path, "router": {"bk": 256, "splits": 16, "warps": 2}}
    if path == "pair":
        config.update(gate_up={"bj": bj, "bk": 512, "bjs": 32, "bks": 256, "warps": 2},
                      down={"bn": 16, "bc": 256, "warps": 8})
    return {"impl": "triton", "config": config}


def test_moe_decode_takes_a_tables_entry_on_its_gpu(decode_on, on_gpu):
    _write(on_gpu, "moe_decode", "NVIDIA_H200", _table("moe_decode", _entry(
        dict(zip("HEIK", DECODE_SHAPE, strict=True)), dtype="float8_e4m3fn",
        rows={"1": _decode_row("pair"), "8": _decode_row("pair", bj=16), "*": _decode_row("grouped")})))
    decode = decode_on("NVIDIA H200")
    tuning = decode._tuning(GPU, DECODE_SHAPE)
    assert tuning.pair_max_tokens == 8
    assert decode._tiles(1, tuning)[0]["bj"] == 8 and decode._tiles(5, tuning)[0]["bj"] == 16
    assert tuning.router == {"bk": 256, "splits": 16, "warps": 2}


def test_moe_decode_keeps_the_builtin_table_where_none_has_the_shape(decode_on):
    decode = decode_on("NVIDIA H200")
    assert decode._tuning(GPU, DECODE_SHAPE) is decode._H200
    assert decode._tuning(GPU) is decode._H200  # route(): no shape
    decode = decode_on("NVIDIA H100 80GB HBM3")
    assert decode._tuning(GPU, DECODE_SHAPE) is decode._H100


THINKER = (2048, 128, 768, 8)  # Qwen3-Omni's Thinker experts at TP1: H, E, I, K


def test_the_routed_path_takes_its_gpus_shipped_entry_and_keeps_the_builtin_table_elsewhere(monkeypatch):
    """bf16 experts (``routed_experts``) take their crossover (and tiles, where it has per-pair
    rows) from the package's moe_decode table for the GPU, the H200's grouped-only Thinker entry
    there. Without an entry (an H100, the Talker's shape) the built-in table runs, as before the
    registry had one."""
    pytest.importorskip("triton")
    from mstar.utils.fused_moe import decode

    def on(name):
        monkeypatch.setattr(registry, "device_key", lambda device: DeviceKey(name, "sm_90"))
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
        registry.reset_lookups()
        return lambda shape: decode._tuning(GPU, shape, torch.bfloat16)

    try:
        assert on("NVIDIA H200")(THINKER) is not decode._UNSCALED
        assert on("NVIDIA H200")((1024, 128, 384, 8)) is decode._UNSCALED  # the Talker's
        assert on("NVIDIA H100 80GB HBM3")(THINKER) is decode._UNSCALED
    finally:
        decode._TUNINGS.clear()


def test_the_routed_paths_lookup_is_a_constant_to_dynamo(decode_on, on_gpu):
    """The routed path decides and launches inside compiled forwards (dynamic=False for a
    captured bucket, dynamic=None for an eager one): the table lookup, the fit check and the
    tiles unpacked into a launch must not break the graph there."""
    _write(on_gpu, "moe_decode", "NVIDIA_H200", _table("moe_decode", _entry(
        {"H": 64, "E": 8, "I": 32, "K": 2}, dtype="bfloat16", rows={
            "2": {"impl": "triton", "config": {"path": "pair", "gate_up": {"bj": 4, "bk": 64, "warps": 4},
                                               "down": {"bn": 32, "bc": 32, "warps": 4}}},
            "*": {"impl": "triton", "config": {"path": "grouped"}}})))
    decode = decode_on("NVIDIA H200")

    def launch(x, *, bj, bk, warps):
        return x + bj + bk + warps

    def crossover(x, w):
        tuning = decode._tuning(GPU, (x.shape[1], w.shape[0], w.shape[1], 2), x.dtype)
        assert decode.routed_fits(x.shape[1], w.shape[1], tuning)
        return launch(x * tuning.pair_max_tokens, **decode._tiles(x.shape[0], tuning)[0])

    for dynamic in (False, None):
        torch._dynamo.reset()
        decode._TUNINGS.clear()
        run = torch.compile(crossover, dynamic=dynamic, fullgraph=True)
        for tokens in (1, 3, 5):
            x = torch.ones(tokens, 64, dtype=torch.bfloat16)
            assert torch.equal(run(x, torch.zeros(8, 32)), x * 2 + 4 + 64 + 4)


def test_the_moe_decode_sweep_writes_the_tiles_the_builtin_table_launches():
    """A bucket that keeps the built-in table is written as the tiles that table launches there,
    and such a row launches them again."""
    pytest.importorskip("triton")
    from benchmark.kernels.moe_decode import as_row, as_tuning
    from mstar.utils.fused_moe import decode

    for builtin in (decode._H200, decode._H100):
        for m in range(1, 12):
            row = as_row(builtin, m)
            assert row.config is not None
            tuning = as_tuning(row, builtin)
            if m <= builtin.pair_max_tokens:
                assert row.config["path"] == "pair" and decode._tiles(m, tuning) == decode._tiles(m, builtin)
            else:
                assert row.config["path"] == "grouped" and m > tuning.pair_max_tokens
            assert tuning.router == builtin.router


@pytest.mark.parametrize("rows, match", [
    ({"1": "pair"}, "must be '\\*'"),
    ({"*": "pair"}, "ends with the '\\*' row"),
    ({"4": "grouped", "*": "grouped"}, "per-pair ones"),
    ({"1": "pair", "4": "grouped", "8": "pair", "*": "grouped"}, "per-pair ones"),
    ({"1": "pair", "*": {"impl": "triton", "config": {"path": "grouped", "router": {"bk": 1}}}},
     "one router config"),
    ({"*": {"impl": "triton", "config": {"path": "grouped"}}}, "one router config"),
])
def test_moe_decode_entries_are_per_pair_rows_then_the_grouped_star_row(rows, match):
    pytest.importorskip("triton")
    from mstar.utils.fused_moe import decode

    rows = {k: _decode_row(v) if isinstance(v, str) else v for k, v in rows.items()}
    entry = parse_table(_table("moe_decode", _entry({"H": 64, "E": 8, "I": 32, "K": 2}, rows,
                                                    dtype="float8_e4m3fn")), "moe_decode", "t")[0]
    with pytest.raises(ValueError, match=match):
        registry.get_op("moe_decode").check_rows(entry.rows, "t")
        decode._from_entry(entry)
