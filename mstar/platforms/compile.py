"""The platform's Inductor settings for one compiled callable, and process-wide fixes to
Inductor's compile pool and its autotuning."""

from __future__ import annotations

import copy
import functools
import logging
import os
import weakref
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


def install_inductor_fixes(compile_pool: bool) -> None:
    """Both process-wide Inductor fixes, before the process's first compile: split scans kept in
    their workspace, and with ``compile_pool`` the compile pool built without its idle retire
    (`start_compile_pool`). `EngineManager.build` calls it before it loads a node, since a
    submodule can compile at load (klein warms its VAE decode), `Engine.load_model` for an engine
    built outside `EngineManager.build`, a test session once, and a spawned test rank that
    compiles. It may be called any number of times: the split scans are kept once per process,
    and the pool is built only where torch holds none, as after a fork or
    `shutdown_compile_workers`."""
    keep_split_scans_in_their_workspace()
    if compile_pool:
        start_compile_pool()


# the pools `start_compile_pool` has checked, so each is warned of once however often it runs
_checked_pools: weakref.WeakSet = weakref.WeakSet()


def start_compile_pool() -> None:
    """Build Inductor's compile pool without its idle retire, before the process's first compile.

    Inductor's compile sidecar retires a pool that returned nothing for a minute with
    ``shutdown(wait=False)``, and forks a new one for the next compile. A worker of the new pool
    forked while a thread of the old pool holds one of its locks inherits that lock held, and
    when it frees the old pool (multiprocessing drops it right after the fork) the pool's weakref
    callback waits on the lock forever, and so does the compile that gave the worker a job
    (pytorch/pytorch#200848). Before CPython 3.12.8 and 3.13.1 the callback took the shutdown
    lock, which the old pool's manager thread holds while it joins the old workers. Since then it
    takes the lock of the pool's wakeup pipe, which the manager thread holds while it closes the
    pipe: a shorter window, not none. So the pool never retires, on every Python, until a torch
    release joins the retired pool before it forks the next (pytorch/pytorch#201530, open), which
    is when this wants a torch-version gate.

    One way to that hang remains, and is not new: when a compile process dies (OOM-killed, a
    segfault), the sidecar drops the broken pool and forks a new one at once
    (``SubprocMain.submit``, ``subproc_pool.py`` lines 403-412 in torch 2.10), while the broken
    pool's manager thread may still hold the lock above (its wakeup pipe's, or before CPython
    3.12.8 and 3.13.1 its shutdown lock). Torch does so through 2.14; 2.15 shuts the broken pool
    down and waits for it first.

    The pool reads ``quiesce_async_compile_pool`` once, when it is built, so the setting is
    patched only around the build: as a config value it is part of every graph's cache key. The
    first caller builds the pool torch keeps, so this must run before anything compiles. Torch
    drops its pool after a fork and in ``shutdown_compile_workers``, and builds another at the
    next compile, so this is not done once per process: each call builds one where torch holds
    none. It warns, once a pool, when the pool still retires, which happens if one was built first
    or the setting is forced from the environment, and when another process compiles the graphs
    (`_warn_on_a_compile_subprocess`).

    ``TORCH_WARM_POOL`` set to anything but 1 is torch's switch for no pool before the first
    compile (``maybe_warm_pool``), and this then builds none either; the pool Inductor builds at
    the first compile retires, which this warns of once (`_warn_on_a_pool_built_at_first_compile`).
    """
    import torch._inductor.config as inductor_config
    from torch._inductor.async_compile import AsyncCompile
    from torch._inductor.compile_worker.subproc_pool import SubprocPool

    if os.environ.get("TORCH_WARM_POOL", "1") == "1":
        with inductor_config.patch(quiesce_async_compile_pool=False):
            AsyncCompile.warm_pool()
    elif not AsyncCompile.process_pool.cache_info().currsize:
        _warn_on_a_pool_built_at_first_compile()
        return
    if not AsyncCompile.process_pool.cache_info().currsize:
        return  # one compile thread: no pool, nor in a compile subprocess, which decides it alike
    pool = AsyncCompile.process_pool()
    if pool in _checked_pools:
        return
    _checked_pools.add(pool)
    _warn_on_a_compile_subprocess()
    if isinstance(pool, SubprocPool) and pool.timer is not None:
        if os.environ.get("TORCH_WARM_POOL", "1") != "1":
            # Inductor built it at a compile before this call, as TORCH_WARM_POOL has it: that cause
            _warn_on_a_pool_built_at_first_compile()
            return
        logger.warning(
            "Inductor's compile pool retires after a minute without a compile, and a compile after "
            "that can hang (pytorch/pytorch#200848). Either something compiled before this process "
            "built its pool, or TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL forces the retire: torch "
            "reads any value but 0 or an empty one as on.",
        )


@functools.cache
def _warn_on_a_pool_built_at_first_compile() -> None:
    """Torch builds the pool at the first compile under the config this process keeps, so with
    more than one compile thread a ``SubprocPool`` that retires, unless the environment forces the
    retire off."""
    import torch._inductor.config as inductor_config
    from torch._inductor.async_compile import get_compile_threads

    if (
        get_compile_threads() > 1
        and inductor_config.worker_start_method == "subprocess"
        and inductor_config.quiesce_async_compile_pool
    ):
        # the retire is on here, so where the environment sets the config, it forces the retire
        forced = "TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL" in os.environ
        logger.warning(
            "TORCH_WARM_POOL=%s starts no compile pool before the first compile, so the one Inductor "
            "builds then retires after a minute without a compile, and a compile after that can hang "
            "(pytorch/pytorch#200848). %s",
            os.environ["TORCH_WARM_POOL"],
            "TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL forces the retire as well: unset both to have M* "
            "build the pool without it." if forced else "Unset it to have M* build the pool without the retire.",
        )


def _warn_on_a_compile_subprocess() -> None:
    """With ``TORCHINDUCTOR_FX_COMPILE_MODE=subprocess`` a child process compiles each graph, and
    it builds a compile pool of its own under the config this process keeps, so the retire is on
    there unless it is off here: the patch around this process's build doesn't reach it.

    The child's pool could be built under the same patch only by code that runs in the child
    before its first graph, and torch 2.10 runs none of a caller's there. The child is a
    ``SubprocPool(1, kind=SubprocKind.SPAWN)``, with the default pickler and no initializer
    (``compile_fx_subproc.py`` lines 50-62); its sidecar and worker run only torch's own setup
    and ``_async_compile_initializer`` before the jobs (``compile_worker/__main__.py`` lines
    68-74, ``subproc_pool.py`` lines 437-446); and its job is ``_run_in_child_subprocess``, which
    applies this process's config and compiles (``compile_fx_subproc.py`` lines 46-48 and 87-92,
    ``compile_fx_ext.py`` lines 529-548). Turning the retire off in the config this process keeps
    would move every graph's cache key. ``TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL=0`` set only
    while torch starts the child (it builds that pool once and copies this process's environment
    into it) would reach the child alone, but it means building torch's private pool from here,
    with ``os.environ`` changed under every other thread of the process, so this only says so."""
    import torch._inductor.config as inductor_config

    try:
        from torch._inductor import compile_fx
    except ImportError:  # then Inductor compiles nothing here either
        return
    if (
        getattr(getattr(compile_fx, "fx_compile_mode", None), "name", None) == "SUBPROCESS"
        and inductor_config.quiesce_async_compile_pool  # the child's, from this process's config
    ):
        logger.warning(
            "TORCHINDUCTOR_FX_COMPILE_MODE has Inductor compile in a child process, whose compile "
            "pool still retires after a minute without a compile, so a compile after that can hang "
            "(pytorch/pytorch#200848). Unset it, or set TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL=0 "
            "for every process, which moves every graph's cache key.",
        )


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
    Process-wide; `install_inductor_fixes` installs it before anything compiles.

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
    count with its other dims static. Marked per call, since a call inside a
    captured forward inherits the runner's ``dynamic=False``, which would
    otherwise compile it once per bucket."""
    options = deterministic_inductor_options()
    run = with_inductor_overrides(torch.compile(fn, options=options or None))
    if not dynamic_args:
        return run

    def call(*args):
        for i in dynamic_args:
            torch._dynamo.maybe_mark_dynamic(args[i], 0)
        return run(*args)

    return call
