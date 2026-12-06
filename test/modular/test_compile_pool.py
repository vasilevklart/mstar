"""Where a retired compile pool can hang the next one (CPython before 3.12.8 and 3.13.1), a
worker builds Inductor's compile pool without its idle retire as it starts, before it loads its
model (``mstar.platforms.compile.start_compile_pool`` says why).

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
from mstar.utils import knobs
from mstar.worker import worker as worker_mod


def _run(code: str, timeout: float = 90) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", code], start_new_session=True,
        env={**os.environ, "TORCHINDUCTOR_COMPILE_THREADS": "4"},
    )
    try:
        assert proc.wait(timeout=timeout) == 0
    except subprocess.TimeoutExpired:
        pytest.fail(f"no exit in {timeout} s")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the sidecar and its workers
        except ProcessLookupError:
            pass


def test_the_pool_it_builds_never_retires_and_leaves_the_cache_key_alone():
    _run("""
import os
import torch._inductor.config as config
from torch._inductor.async_compile import AsyncCompile
from mstar.platforms import compile as compile_mod

compile_mod.RETIRED_POOL_CAN_HANG = True
key = config.save_config_portable()
compile_mod.start_compile_pool()
assert config.save_config_portable() == key, "a graph's cache key moved"
assert AsyncCompile.process_pool().timer is None, "the pool retires after a minute without a compile"
os._exit(0)  # skips the exit-time pool shutdown, which waits for every worker
""")


@pytest.mark.parametrize("compile_pool", [True, False])
def test_the_fixes_keep_split_scans_everywhere_and_start_the_pool_where_asked(monkeypatch, compile_pool):
    calls = []
    monkeypatch.setattr(compile_mod, "keep_split_scans_in_their_workspace", lambda: calls.append("split scans"))
    monkeypatch.setattr(compile_mod, "start_compile_pool", lambda: calls.append("pool"))
    compile_mod.install_inductor_fixes(compile_pool)
    assert calls == ["split scans"] + ["pool"] * compile_pool


class _StoppedError(Exception):
    pass


@pytest.mark.parametrize("available", [True, False])
def test_a_worker_installs_the_fixes_before_it_loads_its_model(monkeypatch, available):
    # a submodule can compile at load (klein warms its VAE decode), and the first compile builds the pool.
    # The worker stops at its step-CPU plan, which comes before the dist init and the build that loads the model.
    installed = []

    def install(*, compile_pool):
        installed.append(compile_pool)

    monkeypatch.setattr(worker_mod, "install_inductor_fixes", install)
    monkeypatch.setattr(
        worker_mod.Worker, "device_capability", SimpleNamespace(is_accelerator=False, is_available=available),
    )

    def cpu_plan(*args):
        assert installed == [available]
        raise _StoppedError

    monkeypatch.setattr(worker_mod.Worker, "_plan_step_cpus", cpu_plan)
    monkeypatch.setattr(knobs, "_CONFIGURED", {})
    with pytest.raises(_StoppedError):
        worker_mod.Worker(
            "w0", ["w0"], None, [], {}, {}, {}, {}, sharding_config=None, parallel_groups=None,
            device=torch.device("cpu"),
        )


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
