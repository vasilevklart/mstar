"""Inductor's compile pool is built without its idle retire, on every Python, before anything
compiles: `EngineManager.build` installs the fixes before it loads a node, and `Engine.load_model`
for an engine built alone (``mstar.platforms.compile.start_compile_pool`` says why).

The pool checks run a real sidecar in a fresh process of their own, since torch keeps the first
pool a process builds and the session has installed the fixes in this one already."""

import os
import signal
import subprocess
import sys

import pytest

from mstar.platforms import compile as compile_mod

FORCE = "TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL"
# what the pool and its warnings depend on, at torch's defaults (a SubprocPool, graphs compiled in
# this process) unless a test sets them
PINNED = (FORCE, "TORCHINDUCTOR_FX_COMPILE_MODE", "TORCHINDUCTOR_WORKER_START")


def _run(code: str, env: dict[str, str] | None = None, timeout: float = 90) -> None:
    base = {k: v for k, v in os.environ.items() if k not in PINNED}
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
compile_mod.start_compile_pool()  # as the engine manager and then the engine do
assert AsyncCompile.process_pool.cache_info().currsize == 1, "no pool"
assert (AsyncCompile.process_pool().timer is not None) is {retires}, "the pool's retire"
said = [r.getMessage() for r in records if "retires after a minute" in r.getMessage()]
assert len(said) == {int(retires)}, records  # once a pool
os._exit(0)
""", env=None if forced is None else {FORCE: forced})


@pytest.mark.parametrize("dropped_by", ["shutdown", "fork"])
def test_a_pool_torch_drops_is_built_again_without_the_retire(dropped_by):
    # torch drops its pool in shutdown_compile_workers and in a forked child, and builds another,
    # with the retire, at the next compile unless the fixes are installed again there
    _run(f"""
import os
from torch._inductor.async_compile import AsyncCompile, shutdown_compile_workers
from mstar.platforms import compile as compile_mod

compile_mod.install_inductor_fixes(compile_pool=True)
first = AsyncCompile.process_pool()
if {dropped_by!r} == "shutdown":
    shutdown_compile_workers()
elif os.fork():
    _, status = os.wait()
    os._exit(os.waitstatus_to_exitcode(status))
assert AsyncCompile.process_pool.cache_info().currsize == 0, "torch kept its pool"
compile_mod.install_inductor_fixes(compile_pool=True)
assert AsyncCompile.process_pool.cache_info().currsize == 1, "no pool"
second = AsyncCompile.process_pool()
assert second is not first and second.timer is None, "the pool built again retires"
os._exit(0)
""")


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


@pytest.mark.parametrize("available", [True, False])
def test_an_engine_built_alone_installs_the_fixes(available):
    # outside EngineManager.build and the session's fixture: split scans as it is built, the pool as it loads
    _run(f"""
import os
import torch
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.engine import Engine
from mstar.utils.device import DeviceCapability

tuned = CoordescTuner.value_too_small
engine = Engine(graph_runtime=None)
assert CoordescTuner.value_too_small is not tuned, "split scans unguarded"
DeviceCapability.is_available = property(lambda self: {available})
engine.load_model({{}}, [], WorkerParallelGroups(num_workers=1, global_rank=0), torch.device("cpu"), None)
pools = AsyncCompile.process_pool.cache_info().currsize
assert pools == {int(available)}, f"{{pools}} compile pools"
assert not pools or AsyncCompile.process_pool().timer is None, "the pool retires"
os._exit(0)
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


@pytest.mark.parametrize(
    ("mode", "forced", "warns"), [("subprocess", None, True), ("subprocess", "0", False), (None, None, False)],
    ids=["subprocess", "subprocess-retire-off", "in-process"],
)
def test_a_compile_subprocess_whose_pool_retires_is_named(mode, forced, warns):
    # the child's pool takes the retire from this process's config, which the forced 0 turns off
    _run(f"""
import logging
import os
from mstar.platforms import compile as compile_mod

records = []
handler = logging.Handler()
handler.emit = records.append
logging.getLogger(compile_mod.__name__).addHandler(handler)
compile_mod._warn_on_a_compile_subprocess()
assert any("compile pool still retires" in r.getMessage() for r in records) is {warns}, records
os._exit(0)
""", env={k: v for k, v in (("TORCHINDUCTOR_FX_COMPILE_MODE", mode), (FORCE, forced)) if v is not None})
