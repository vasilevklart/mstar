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
    """A forward whose graph break sits inside a nested call, as a decoder's resource calls do."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer() for _ in range(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return x.sum(-1)


def _inputs(tokens: int) -> tuple[torch.Tensor]:
    return (torch.randn(tokens, 16),)


@pytest.fixture
def stack():
    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(0)
    # the bit-exact comparison below holds for a fixed intra-op thread count
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield _Stack().eval()
    torch.set_num_threads(threads)
    torch._dynamo.reset()


def _frames() -> int:
    return counters["frames"]["ok"]


def test_each_bucket_compiles_static_kernels_that_match_a_static_compile(stack):
    compiled = compile_captured(stack.forward, "default")
    static = torch.compile(stack.forward, fullgraph=False, dynamic=False)
    with torch.no_grad():
        for tokens in BUCKETS:
            (x,) = _inputs(tokens)
            out, codes = run_and_get_code(compiled, x)
            assert codes, f"bucket {tokens} compiled nothing"
            for code in codes:
                assert not SIZE_SYMBOL.search(code), f"bucket {tokens} compiled a kernel over a size symbol"
            assert torch.equal(out, static(x))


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
            with pytest.raises(platform_compile.CompileRefused, match="its trace has not compiled"):
                compiled(*_inputs(BUCKETS[1]))


def _transposed(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(x.t(), weight)


def test_a_shape_a_later_trace_took_compiles_on_one_eager_call(stack):
    """A frame traced again for a later shape can take an earlier one from the trace that compiled it, and refuse it
    in a capture. Here the first trace infers a column slice's stride from its size, and the second, at a narrower
    slice, makes the stride a symbol of its own and admits the first width too. One eager call compiles it there,
    so the runner captures it again after one (`AcceleratorGraphRunner.warmup_and_capture`)."""
    compiled = compile_captured(_transposed, "default")
    columns, weight = torch.randn(16, 32), torch.randn(4, 16)
    with torch.no_grad():
        # the widest first, as capture sizing orders them
        for width in (32, 8, 16):
            compiled(columns[:, :width], weight)
        with torch.compiler.set_stance("fail_on_recompile"), pytest.raises(platform_compile.CompileRefused):
            compiled(columns[:, :32], weight)
        compiled(columns[:, :32], weight)
        with torch.compiler.set_stance("fail_on_recompile"):
            out = compiled(columns[:, :32], weight)
    torch.testing.assert_close(out, _transposed(columns[:, :32], weight))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="captures a CUDA graph")
def test_a_refused_capture_captures_after_one_eager_call(stack):
    """The same inside CUDA graph captures: the refusal leaves `capture_into_graph` as itself, the pool usable, and
    the capture after one eager call replays the shape."""
    from mstar.engine.accelerator_graph_runner import capture_into_graph
    from mstar.utils.device import DeviceCapability

    device = torch.device("cuda", 0)
    pool = DeviceCapability.of("cuda").graph_backend.graph_pool_handle()
    compiled = compile_captured(_transposed, "default")
    columns, weight = torch.randn(16, 32, device=device), torch.randn(4, 16, device=device)
    with torch.no_grad():
        for width in (32, 8, 16):
            compiled(columns[:, :width], weight)

        def widest():
            return compiled(columns[:, :32], weight)

        with pytest.raises(platform_compile.CompileRefused):
            capture_into_graph(widest, pool, device, None)
        widest()
        graph, out = capture_into_graph(widest, pool, device, None)
        columns.copy_(torch.randn_like(columns))
        graph.replay()
        torch.cuda.synchronize()
    torch.testing.assert_close(out, _transposed(columns[:, :32], weight))


def _gates(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(a).sum(-1) + b.sum(-1)


@torch.compiler.disable
def _resource_helper(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A resource's eager call that runs a compiled helper (`compiled`), as GDN's gates do."""
    return platform_compile.compiled(_gates, dynamic_args=(0, 1))(a, b)


def _with_helper(x: torch.Tensor) -> torch.Tensor:
    h = torch.tanh(x)
    return _resource_helper(h, h[:, :8].contiguous()) * 2


def _helper_symbols(compiled) -> set[str]:
    symbols = set()
    with torch.no_grad():
        for tokens in BUCKETS[:2]:
            _, codes = run_and_get_code(compiled, torch.randn(tokens, 16))
            for code in codes:
                if "sigmoid" in code:
                    symbols |= {name for name in SIZE_SYMBOL.findall(code) if not name.startswith("k")}
    return symbols


def test_a_compiled_helper_the_forward_calls_keeps_its_own_shapes(stack):
    """The helper compiles inside the captured forward's call, under its symbolic shapes and its config, and keeps
    the shapes it had under a static forward: only the marked dims symbolic."""
    static = _helper_symbols(torch.compile(_with_helper, fullgraph=False, dynamic=False))
    torch._dynamo.reset()
    per_shape = _helper_symbols(compile_captured(_with_helper, "default"))
    assert len(static) == 2 and len(per_shape) == len(static), (static, per_shape)


def test_a_graph_without_size_inputs_compiles_as_inductor_does(monkeypatch):
    compiled = []
    backend = platform_compile.PerShapeInductor()
    monkeypatch.setattr(backend, "_inductor", lambda gm, inputs: compiled.append(inputs) or gm.forward)
    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    x = torch.ones(3)
    assert backend(gm, [x]) == gm.forward
    assert compiled == [[x]]
