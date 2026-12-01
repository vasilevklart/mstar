"""`compile_captured`: a capture config's forward is traced by Dynamo once per frame, not once per bucket, and each
bucket still gets a static compile (`PerShapeInductor`)."""

import re

import pytest
import torch
from torch._dynamo.utils import counters
from torch._inductor.utils import run_and_get_code

from mstar.engine.accelerator_graph_runner import compile_captured
from mstar.platforms import compile as platform_compile

BUCKETS = (8, 2, 4, 16, 32)
# Inductor's names for size symbols in generated code
SIZE_SYMBOL = re.compile(r"\bk?s\d+\b")


@torch.compiler.disable
def _stateful(x: torch.Tensor) -> torch.Tensor:
    """Stands in for a resource call: eager, behind a graph break."""
    return x * 2


@torch.library.custom_op("mstar_test::scale_by", mutates_args=())
def _scale_by(x: torch.Tensor, factor: float) -> torch.Tensor:
    """An op taking a float, as the fused norms take their epsilon."""
    return x * factor


@_scale_by.register_fake
def _(x: torch.Tensor, factor: float) -> torch.Tensor:
    return torch.empty_like(x)


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 16)
        self.factor = 0.5

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return _scale_by(torch.relu(self.proj(_stateful(torch.tanh(h)))), self.factor)


class _Stack(torch.nn.Module):
    """A forward whose graph break sits inside a nested call, as a decoder's resource calls do. ``rows`` stands in
    for a per-row input whose length a bucket sets apart from its token count."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer() for _ in range(2))

    def forward(self, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return x.sum(-1)[: rows.shape[0]] + rows


def _inputs(tokens: int, rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(tokens, 16), torch.randn(tokens if rows is None else rows)


@pytest.fixture
def stack():
    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(0)
    yield _Stack().eval()
    torch._dynamo.reset()


def _frames() -> int:
    return counters["frames"]["ok"]


def test_each_bucket_compiles_static_kernels_that_match_a_static_compile(stack):
    compiled = compile_captured(stack.forward, "default")
    static = torch.compile(stack.forward, fullgraph=False, dynamic=False)
    with torch.no_grad():
        for tokens in BUCKETS:
            x, rows = _inputs(tokens)
            out, codes = run_and_get_code(compiled, x, rows)
            assert codes, f"bucket {tokens} compiled nothing"
            for code in codes:
                assert not SIZE_SYMBOL.search(code), f"bucket {tokens} compiled a kernel over a size symbol"
            assert torch.equal(out, static(x, rows))


def test_frames_are_traced_once_not_once_per_bucket(stack):
    compiled = compile_captured(stack.forward, "default")
    with torch.no_grad():
        compiled(*_inputs(BUCKETS[0]))
        per_trace = _frames()
        for tokens in BUCKETS[1:]:
            compiled(*_inputs(tokens))
        assert _frames() == per_trace
        torch._dynamo.reset()
        counters.clear()
        static = torch.compile(stack.forward, fullgraph=False, dynamic=False)
        for tokens in BUCKETS:
            static(*_inputs(tokens))
        assert _frames() == len(BUCKETS) * per_trace


def _rows_of(x: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return (torch.tanh(x) * 2).sum(-1)[: rows.shape[0]] + rows + positions[: rows.shape[0]]


def test_every_bucket_compiled_before_capture_replays_without_compiling(stack):
    """Capture refuses recompiles, and runs after every bucket's warm-up: a later trace of a frame must not take
    a bucket an earlier one compiled. The first bucket's three sizes are equal and later ones' differ, which duck
    shapes would trace again, more generally."""
    compiled = compile_captured(_rows_of, "default")
    shapes = [(8, 8, 8), (16, 4, 32), (32, 8, 32), (4, 4, 4)]
    with torch.no_grad():
        for tokens, rows, positions in shapes:
            compiled(torch.randn(tokens, 16), torch.randn(rows), torch.randn(positions))
        traced = _frames()
        with torch.compiler.set_stance("fail_on_recompile"):
            for tokens, rows, positions in shapes:
                compiled(torch.randn(tokens, 16), torch.randn(rows), torch.randn(positions))
    assert traced == 1


def test_configs_of_one_compile_mode_share_their_traces(stack):
    """Two capture configs compile the same frames (a decoder's layers serve every walk): with the same mode, the
    second traces nothing and reuses the first's per-shape compiles."""
    first, second = compile_captured(stack.forward, "default"), compile_captured(stack.forward, "default")
    with torch.no_grad():
        first(*_inputs(BUCKETS[0]))
        traced = _frames()
        with torch.compiler.set_stance("fail_on_recompile"):
            second(*_inputs(BUCKETS[0]))
    assert _frames() == traced


def test_a_new_shape_where_recompiles_are_refused_raises(stack):
    compiled = compile_captured(stack.forward, "default")
    with torch.no_grad():
        compiled(*_inputs(BUCKETS[0]))
        with torch.compiler.set_stance("fail_on_recompile"):
            compiled(*_inputs(BUCKETS[0]))
            with pytest.raises(RuntimeError, match="should have compiled it"):
                compiled(*_inputs(BUCKETS[1]))


def test_a_graph_without_size_inputs_compiles_as_inductor_does(monkeypatch):
    compiled = []
    backend = platform_compile.PerShapeInductor()
    monkeypatch.setattr(backend, "_inductor", lambda gm, inputs: compiled.append(inputs) or gm.forward)
    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    x = torch.ones(3)
    assert backend(gm, [x]) == gm.forward
    assert compiled == [[x]]
