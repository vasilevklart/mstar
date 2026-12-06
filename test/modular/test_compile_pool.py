"""Inductor's compile pool is built without its idle retire, on every Python, before anything
compiles: `EngineManager.build` installs the fixes before it loads a node
(``mstar.platforms.compile.start_compile_pool`` says why).

The pool checks run a real sidecar in a fresh process of their own, since torch keeps the first
pool a process builds and the session has installed the fixes in this one already."""

import os
import signal
import subprocess
import sys

import pytest

from mstar.platforms import compile as compile_mod

FORCE = "TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL"


def _run(code: str, env: dict[str, str] | None = None, timeout: float = 90) -> None:
    base = {k: v for k, v in os.environ.items() if k != FORCE}  # unforced unless a test forces it
    proc = subprocess.Popen(
        [sys.executable, "-c", code], start_new_session=True,
        env={**base, "TORCHINDUCTOR_COMPILE_THREADS": "4", **(env or {})},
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

key = config.save_config_portable()
compile_mod.start_compile_pool()
assert config.save_config_portable() == key, "a graph's cache key moved"
assert AsyncCompile.process_pool.cache_info().currsize == 1, "it built no pool"
assert AsyncCompile.process_pool().timer is None, "the pool retires after a minute without a compile"
os._exit(0)  # skips the exit-time pool shutdown, which waits for every worker
""")


# torch reads "1" and "0" as booleans and keeps any other value as it is, so only "0" and "" are off
@pytest.mark.parametrize(
    ("forced", "built_first", "retires"),
    [("0", False, False), ("", False, False), ("1", False, True), ("false", False, True), (None, True, True)],
    ids=["0", "empty", "1", "false", "built-first"],
)
def test_a_pool_that_still_retires_is_named(forced, built_first, retires):
    _run(f"""
import logging
import os
from torch._inductor.async_compile import AsyncCompile
from mstar.platforms import compile as compile_mod

records = []
handler = logging.Handler()
handler.emit = records.append
logging.getLogger(compile_mod.__name__).addHandler(handler)
if {built_first}:
    AsyncCompile.warm_pool()  # something compiled first
compile_mod.start_compile_pool()
assert AsyncCompile.process_pool.cache_info().currsize == 1, "no pool"
assert (AsyncCompile.process_pool().timer is not None) is {retires}, "the pool's retire"
assert any("retires after a minute" in r.getMessage() for r in records) is {retires}, records
os._exit(0)
""", env=None if forced is None else {FORCE: forced})


@pytest.mark.parametrize("available", [True, False])
def test_engine_manager_build_installs_the_fixes_before_it_loads_a_node(available):
    # in a fresh process, which the session's fixture never reached; the node's load checks them
    _run(f"""
import os
import types
import torch
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.testing_utils.model import make_model
from mstar.worker.engine_manager import EngineManager

tuned = CoordescTuner.value_too_small


def get_submodule(self, name, *args, **kwargs):
    assert CoordescTuner.value_too_small is not tuned, "split scans unguarded at load"
    pools = AsyncCompile.process_pool.cache_info().currsize
    assert pools == {int(available)}, f"{{pools}} compile pools at load"
    assert not pools or AsyncCompile.process_pool().timer is None, "the pool retires"
    os._exit(0)


EngineManager.build(
    {{"n"}}, torch.device("cpu"), {{"node_groups": [{{"node_names": ["n"], "ranks": [0]}}]}},
    WorkerParallelGroups(num_workers=1, global_rank=0),
    TransferEngineInfo(my_entity_id="t", my_session_id="t", transfer_engine=LocalTransferEngine("t")),
    make_model(get_submodule=get_submodule), types.SimpleNamespace(),
    device_capability=types.SimpleNamespace(is_available={available}, is_accelerator=False),
)
raise SystemExit("the node never loaded")
""")


@pytest.mark.parametrize("compile_pool", [True, False])
def test_the_fixes_keep_split_scans_everywhere_and_start_the_pool_where_asked(monkeypatch, compile_pool):
    calls = []
    monkeypatch.setattr(compile_mod, "keep_split_scans_in_their_workspace", lambda: calls.append("split scans"))
    monkeypatch.setattr(compile_mod, "start_compile_pool", lambda: calls.append("pool"))
    compile_mod.install_inductor_fixes(compile_pool)
    assert calls == ["split scans"] + ["pool"] * compile_pool


def test_one_compile_thread_builds_no_pool_and_warns_of_none():
    # a compile subprocess reads the same thread count, so it builds no pool to retire either
    _run("""
import logging
import os
from torch._inductor.async_compile import AsyncCompile
from mstar.platforms import compile as compile_mod

records = []
handler = logging.Handler()
handler.emit = records.append
logging.getLogger(compile_mod.__name__).addHandler(handler)
compile_mod.start_compile_pool()
assert AsyncCompile.process_pool.cache_info().currsize == 0, "a pool"
assert not records, records
os._exit(0)
""", env={"TORCHINDUCTOR_COMPILE_THREADS": "1", "TORCHINDUCTOR_FX_COMPILE_MODE": "subprocess"})


@pytest.mark.parametrize(("mode", "warns"), [("SUBPROCESS", True), ("NORMAL", False)])
def test_a_compile_subprocess_is_named(monkeypatch, caplog, mode, warns):
    from torch._inductor import compile_fx

    monkeypatch.setattr(compile_fx, "fx_compile_mode", compile_fx.FxCompileMode[mode])
    with caplog.at_level("WARNING", logger=compile_mod.__name__):
        compile_mod._warn_on_a_compile_subprocess()
    assert ("compile pool still retires" in caplog.text) is warns
