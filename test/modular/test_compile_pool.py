"""Where a retired compile pool can hang the next one (CPython before 3.12.8 and 3.13.1), a
worker builds Inductor's compile pool without its idle retire, before it touches its model
(``mstar.platforms.compile.start_compile_pool`` says why).

The pool check runs a real sidecar in a process of its own, since torch keeps the first pool a
process builds. The rest replace the pool or the call."""

import logging
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from mstar.platforms import compile as compile_mod
from mstar.worker import engine_manager


def _run(code: str, timeout: float = 90) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", code], start_new_session=True,
        env={**os.environ, "TORCHINDUCTOR_COMPILE_THREADS": "4"},
    )
    try:
        rc = proc.wait(timeout=timeout)
        assert rc != 3, "a compile job hung"
        assert rc == 0
    except subprocess.TimeoutExpired:
        pytest.fail(f"no exit in {timeout} s")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the sidecar and its workers
        except ProcessLookupError:
            pass


def test_a_compile_right_after_the_pools_idle_minute_returns():
    # One worker of the first pool takes 10 s to exit, so a retire would hold the old pool's
    # shutdown lock that long and the next pool's workers would fork inside that window (idle
    # workers exit in milliseconds, which makes the race rare but not absent). Then the idle
    # timer's moment and a job that runs a GC. On a Python that hangs, a pool that retires and
    # rebuilds hangs here; on any Python, one that would retire fails the timer check.
    _run("""
import functools, gc, os, time
import torch._inductor.config as config
from torch._inductor.async_compile import AsyncCompile
from mstar.platforms import compile as compile_mod

compile_mod.RETIRED_POOL_CAN_HANG = True
key = config.save_config_portable()
compile_mod.start_compile_pool()
assert config.save_config_portable() == key, "a graph's cache key moved"
pool = AsyncCompile.process_pool()
slow_exit = "import multiprocessing.util, time; multiprocessing.util.Finalize(None, time.sleep, (10,), exitpriority=1)"
pool.submit(functools.partial(exec, slow_exit)).result(timeout=30)
retires = pool.timer is not None
if retires:
    pool.timer.call()
time.sleep(0.5)
try:
    pool.submit(gc.collect).result(timeout=20)
except TimeoutError:
    os._exit(3)
assert not retires, "the pool retires after a minute without a compile"
os._exit(0)  # skips the exit-time pool shutdown, which waits for every worker
""")


class _ModelTouchedError(Exception):
    pass


class _Model:
    def __getattr__(self, name):
        raise _ModelTouchedError


@pytest.mark.parametrize("available", [True, False])
def test_a_worker_starts_the_compile_pool_before_it_touches_the_model(monkeypatch, available):
    # a model can compile at load (klein warms its VAE decode), and the first compile builds the pool
    started = []
    monkeypatch.setattr(engine_manager, "start_compile_pool", lambda: started.append(True))
    with pytest.raises(_ModelTouchedError):
        engine_manager.EngineManager.build(
            node_names={"node"}, device=torch.device("cpu"), model_config={}, parallel_groups=None,
            transfer_engine_info=None, model=_Model(), graph_runtime=None,
            device_capability=SimpleNamespace(is_available=available), conductor_digests={},
        )
    assert started == [True] * available


def _fake_pool(monkeypatch, timer):
    from torch._inductor.async_compile import AsyncCompile
    from torch._inductor.compile_worker.subproc_pool import SubprocPool

    pool = SubprocPool.__new__(SubprocPool)
    pool.timer = timer
    warmed = []
    monkeypatch.setattr(AsyncCompile, "warm_pool", classmethod(lambda cls: warmed.append(pool)))
    monkeypatch.setattr(AsyncCompile, "process_pool", _Getter(warmed))
    return warmed


class _Getter:
    """``AsyncCompile.process_pool`` as the code reads it: an lru_cache'd builder."""

    def __init__(self, built):
        self.built = built

    def cache_info(self):
        return SimpleNamespace(currsize=len(self.built))

    def __call__(self):
        return self.built[0]


def test_a_python_that_cant_hang_keeps_inductors_pool(monkeypatch):
    monkeypatch.setattr(compile_mod, "RETIRED_POOL_CAN_HANG", False)
    warmed = _fake_pool(monkeypatch, timer=None)
    compile_mod.start_compile_pool()
    assert warmed == []


def test_a_pool_that_still_retires_is_named(monkeypatch, caplog):
    # built before the worker's call, or the setting forced from the environment
    monkeypatch.setattr(compile_mod, "RETIRED_POOL_CAN_HANG", True)
    _fake_pool(monkeypatch, timer=object())
    with caplog.at_level(logging.WARNING, logger=compile_mod.__name__):
        compile_mod.start_compile_pool()
    assert "retires after a minute" in caplog.text

    caplog.clear()
    _fake_pool(monkeypatch, timer=None)
    with caplog.at_level(logging.WARNING, logger=compile_mod.__name__):
        compile_mod.start_compile_pool()
    assert caplog.text == ""
