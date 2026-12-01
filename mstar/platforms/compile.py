"""The platform's Inductor settings for one compiled callable, a process-wide fix to
Inductor's autotuning, and the compile a capture config's buckets share (`compile_per_shape`)."""

from __future__ import annotations

import copy
import functools
import logging
from collections.abc import Callable
from typing import Any

import torch

from mstar.platforms import current_platform

logger = logging.getLogger(__name__)


def with_inductor_overrides(
    fn: Callable[..., Any], num_tokens: int | None = None,
) -> Callable[..., Any]:
    """Wrap ``fn``, a ``torch.compile``'d callable, so it runs under the
    platform's ``inductor_overrides(num_tokens)``.

    torch.compile compiles on call, not when wrapped, so the config is patched
    around every call. With no overrides ``fn`` is returned as is and costs
    nothing extra.

    This resolves ``current_platform``, so call it once the process has its
    device, not at import time.
    """
    overrides = current_platform.inductor_overrides(num_tokens)
    if not overrides:
        return fn

    import torch._inductor.config as inductor_config

    overrides = dict(overrides)

    def forward(*args, **kwargs):
        with inductor_config.patch(**overrides):
            return fn(*args, **kwargs)

    return forward


def _split_scan_minimum(meta: dict) -> int:
    return meta.get("min_split_scan_rblock", 256)  # Inductor's default; it always sets the key


def _below_split_scan_minimum(meta: dict, name: str, val: int) -> bool:
    return (
        meta.get("grid_type") == "SplitScanGrid"
        and name.startswith("R") and name.endswith("BLOCK")
        and val < _split_scan_minimum(meta)
    )


def _raise_split_scan_blocks(tuner: Any) -> None:
    """Recompile, at the minimum block size, any of a split scan's configs below it."""
    meta = tuner.inductor_meta
    results = []
    for result in tuner.compile_results:
        cfg = result.config
        low = [k for k, v in cfg.kwargs.items() if _below_split_scan_minimum(meta, k, v)]
        if not low:
            results.append(result)
            continue
        raised = copy.copy(cfg)
        raised.kwargs = {**cfg.kwargs, **dict.fromkeys(low, _split_scan_minimum(meta))}
        raised.found_by_coordesc = False  # retune from here, and cache what it finds
        if tuner.fn.fn is None:  # compiled in a worker, which dropped the source
            tuner.fn = tuner._reload_kernel().fn
        results.append(tuner._precompile_config(raised))
        logger.info("%s: raised a split scan's %s below the workspace minimum", meta.get("kernel_name"), low)
    tuner.compile_results = results


@functools.cache
def keep_split_scans_in_their_workspace() -> None:
    """Never launch a split scan with a block size below the one its workspace is sized for.
    Process-wide; the engine installs it before anything compiles.

    A split scan (a long 1-D ``cumsum``) sizes its look-back workspace for blocks of at
    least ``config.triton.min_split_scan_rblock``. Coordinate descent's only lower bound is
    zero, so it can tune below that, and the scan then writes past its workspace: an
    illegal memory access, or a silent overwrite of what follows. Such a pick is then
    cached, and comes back through compile workers, the autotune cache and the FX graph
    cache. So the tuner refuses to step below the minimum, which bounds the candidates it
    times, and every other config is raised to it where the parent process builds the
    launchers it runs and starts tuning from. Upstream: pytorch/pytorch#197493.
    """
    try:
        from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except ImportError:
        CoordescTuner = CachingAutotuner = None
    if not (hasattr(CoordescTuner, "value_too_small") and hasattr(CachingAutotuner, "_make_launchers")):
        logger.warning("Inductor's autotuner changed: split scans are not kept inside their workspace")
        return
    below_any = CoordescTuner.value_too_small

    def value_too_small(self, name: str, val: int) -> bool:
        return _below_split_scan_minimum(self.inductor_meta, name, val) or below_any(self, name, val)

    make_launchers = CachingAutotuner._make_launchers

    def _make_launchers(self) -> None:
        if self.inductor_meta.get("grid_type") == "SplitScanGrid" and len(self.launchers) != len(self.compile_results):
            _raise_split_scan_blocks(self)
        make_launchers(self)

    CoordescTuner.value_too_small = value_too_small
    CachingAutotuner._make_launchers = _make_launchers


@functools.cache
def _has_deterministic_mode() -> bool:
    import torch._inductor.config as inductor_config

    if hasattr(inductor_config, "deterministic"):
        return True
    logger.warning(
        "torch %s has no Inductor deterministic mode; compiles that ask for it time "
        "their kernels instead, so their output can differ between server processes",
        torch.__version__,
    )
    return False


def deterministic_inductor_options() -> dict[str, Any]:
    """Inductor options for its deterministic mode (the engine's
    ``DETERMINISTIC_COMPILE_MODE``), for a compile that sets its own options;
    empty, with a warning, on a torch without the mode."""
    return {"deterministic": True} if _has_deterministic_mode() else {}


@functools.cache
def compiled(fn: Callable[..., Any], dynamic_args: tuple[int, ...] = ()) -> Callable[..., Any]:
    """``torch.compile(fn)`` in Inductor's deterministic mode under the
    platform's inductor overrides, built on first call and cached, for a
    module-level helper that a resource runs eagerly (``torch.compiler.disable``)
    inside a captured forward. Deterministic, so the helpers keep their output
    the same across server processes.

    ``dynamic_args`` are the positional tensor args whose dim 0 (a step's token
    count) is marked dynamic on every call, so ``fn`` compiles once for every
    count with its other dims static. ``dynamic=False`` pinned and the marks set
    per call, since a call inside a captured forward would otherwise take the
    runner's dynamic shapes (`compile_per_shape`) and compile with every dim
    symbolic."""
    options = deterministic_inductor_options()
    run = with_inductor_overrides(torch.compile(fn, dynamic=False, options=options or None))
    if not dynamic_args:
        return run
    from torch.fx.experimental import _config as fx_config

    def call(*args):
        for i in dynamic_args:
            torch._dynamo.maybe_mark_dynamic(args[i], 0)
        # torch's default, which `compile_per_shape` turns off around the forward that calls this
        with fx_config.patch(use_duck_shape=True):
            return run(*args)

    return call


def compile_per_shape(
    fn: Callable[..., Any], mode: str | None = None, options: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    """``torch.compile(fn)`` traced by Dynamo once per frame with its sizes symbolic, and compiled by Inductor once
    per shape it is called with, with the sizes constant (`PerShapeInductor`), in ``mode`` with ``options``.

    Symbolic from the first trace: under automatic dynamic shapes a frame's first shape keeps a static entry, and the
    symbolic entry its second shape traces, checked first, would take the first shape again uncompiled, which a
    capture can't do. Without duck shapes for the same reason: dims equal at the first trace would share a symbol, and
    a shape where they differ would trace the frame again. Floats and modules' ints stay constants, as a static
    compile has them: an unspecialized float reaches an op as a tensor's item, which an op taking a float can't
    guard on, and a module's sizes symbolic would only slow every trace. A ``torch.compile`` the forward calls inside
    an eager region inherits all of this, so it pins its own (`compiled`).

    A frame traced again for a later shape (a guard on a size the first trace specialized) can take an earlier
    shape from the trace that compiled it; a capture of that shape is then refused (`CompileRefusedError`). The
    whole-forward capture runner warms it up once more and captures it again; the piecewise runner, none of whose
    regions compiles today, and the thrown-away captures that size lent buckets leave it to run eagerly.
    """
    from torch.fx.experimental import _config as fx_config

    traced = torch.compile(fn, fullgraph=False, dynamic=True, backend=PerShapeInductor(mode, options))

    def call(*args, **kwargs):
        with fx_config.patch(use_duck_shape=False), torch._dynamo.config.patch(
            specialize_float=True, allow_unspec_int_on_nn_module=False,
        ):
            return traced(*args, **kwargs)

    return call


class CompileRefusedError(RuntimeError):
    """A `PerShapeInductor` graph met a shape it has not compiled where compiling is refused (``fail_on_recompile``,
    inside an accelerator graph capture). One eager call at that shape compiles it, and the capture can run again."""


class PerShapeInductor:
    """A ``torch.compile`` backend that compiles a graph traced with symbolic sizes once for each concrete shape it is
    called with, with the sizes as constants, so each shape gets the kernels a static compile makes and only the
    trace is shared (`compile_per_shape`).

    A capture runner compiles one forward for every bucket of a config. Traced static, each bucket's shapes fail the
    last one's guards, so Dynamo traces the whole forward again per bucket, every frame between its graph breaks
    included, on every start, even when Inductor's cache holds every graph. A symbolic graph is compiled here on the
    first call of each value of its size inputs, from those inputs taken as static, through Inductor's FX graph and
    AOT caches. A graph without size inputs compiles as Inductor would.
    """

    def __init__(self, mode: str | None = None, options: dict[str, Any] | None = None):
        self._inductor = torch._TorchCompileInductorWrapper(mode, options, None)

    # Dynamo shares a frame's compiled entries between equal backends, as it does between torch.compile's own
    # Inductor backends of one config: a frame several capture configs run is traced once for all of them.
    def __eq__(self, other: object) -> bool:
        return isinstance(other, PerShapeInductor) and self._inductor == other._inductor

    def __hash__(self) -> int:
        return hash(tuple(sorted((key, repr(value)) for key, value in self._inductor.config.items())))

    def get_compiler_config(self) -> dict[str, Any]:
        return self._inductor.get_compiler_config()

    def reset(self) -> None:
        self._inductor.reset()

    def __call__(self, gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
        sizes = [i for i, value in enumerate(example_inputs) if isinstance(value, torch.SymInt)]
        if not sizes:
            return self._inductor(gm, example_inputs)
        if not _sizes_cover_shapes(example_inputs):
            logger.warning("a graph's shapes use symbols it takes no input for; compiled with symbolic sizes")
            return self._inductor(gm, example_inputs)
        compiled: dict[tuple[int, ...], Callable[..., Any]] = {}

        @torch._dynamo.disable(reason="the compiled graph of one shape")
        def per_shape(*args):
            key = tuple(args[i] for i in sizes)
            fn = compiled.get(key)
            if fn is None:
                fn = compiled[key] = self._compile_static(gm, list(args))
            return fn(*args)

        return per_shape

    def _compile_static(self, gm: torch.fx.GraphModule, args: list[Any]) -> Callable[..., Any]:
        """``gm`` compiled for the shapes of ``args``, its inputs taken as static, in a tracing context whose shape env
        the FX graph cache keys on."""
        from torch._inductor.compile_fx import compile_fx
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        if torch._dynamo.eval_frame._stance.stance == "fail_on_recompile":
            raise CompileRefusedError(
                "a compiled forward met a shape its trace has not compiled where recompiling is refused (inside an "
                "accelerator graph capture): its warm-up didn't run it, or a later trace of the frame took it"
            )
        with torch._guards.tracing(torch._guards.TracingContext(FakeTensorMode(shape_env=ShapeEnv()))):
            # compile_fx may mutate the graph it is given
            return compile_fx(
                copy.deepcopy(gm), args, config_patches=dict(self._inductor.config), ignore_shape_env=True,
            )


def _sizes_cover_shapes(example_inputs: list[Any]) -> bool:
    """Whether the graph's size inputs hold every symbol in its tensor inputs' shapes, so their values fix every
    shape. Dynamo passes each one a graph's shapes use as an input."""
    from torch.fx.experimental.symbolic_shapes import free_symbols

    given = set()
    shaped = set()
    for value in example_inputs:
        if isinstance(value, torch.SymInt):
            given |= free_symbols(value)
        elif isinstance(value, (torch.SymFloat, torch.SymBool)):
            return False
        elif isinstance(value, torch.Tensor):
            shaped |= free_symbols((value.shape, value.stride(), value.storage_offset()))
    return shaped <= given
