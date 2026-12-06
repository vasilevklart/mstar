"""``mps: true``: the conductor's MPS control daemon, against a fake nvidia-cuda-mps-control,
and what the conductor does with ``mps: true`` on each platform."""

import logging
import os
import signal
import stat
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from mstar.conductor.mps import MpsDaemon
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform, XpuPlatform

# Daemon mode (-f) runs until a client sends quit; client mode answers only while it runs.
FAKE_CONTROL = """#!/bin/bash
d=$CUDA_MPS_PIPE_DIRECTORY
if [ "$1" = "-f" ]; then
  [ -n "$FAKE_MPS_FAIL" ] && exit 1
  echo $$ > "$d/daemon"
  echo "$CUDA_VISIBLE_DEVICES" > "$d/visible"
  while [ ! -e "$d/quit" ]; do sleep 0.02; done
  rm -f "$d/daemon"; exit 0
fi
read cmd
[ -e "$d/daemon" ] || exit 1
[ -n "$FAKE_MPS_HANG" ] && exec sleep 30
[ "$cmd" = quit ] && [ -z "$FAKE_MPS_IGNORE_QUIT" ] && touch "$d/quit"
exit 0
"""

REFUSAL = r"mps: true needs a GPU M\* can share between workers"


@pytest.fixture
def fake_control(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "nvidia-cuda-mps-control"
    script.write_text(FAKE_CONTROL)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.fixture
def launch(monkeypatch, fake_conductor):
    """``Conductor._launch_workers`` for two workers on GPU 0 of a deployment with
    ``mps: true``, on the platform given; returns the conductor. ``launch.started``
    lists the ``(worker_id, env)`` of each worker started, and ``launch.shutdown(c)``
    runs the real ``Conductor.shutdown`` on it. A daemon the launch started is also
    stopped at teardown, even if the launch or the test raised."""
    from mstar.conductor import conductor

    started = []
    daemons = []

    class Process:
        def __init__(self, target, kwargs, daemon):
            self.kwargs = kwargs

        def start(self):
            started.append((self.kwargs["worker_id"], self.kwargs["env"]))

        def is_alive(self):
            return False  # start() only records the worker, so there is nothing to stop

        def join(self, timeout=None):
            pass

    class Daemon(MpsDaemon):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            daemons.append(self)

    monkeypatch.setattr(conductor, "MpsDaemon", Daemon)
    monkeypatch.setattr(conductor, "mp", SimpleNamespace(get_context=lambda method: SimpleNamespace(Process=Process)))
    monkeypatch.setattr(conductor, "atexit", SimpleNamespace(register=lambda fn: None))
    # they set process env vars this test doesn't check, which would outlive it
    monkeypatch.setattr(conductor, "apply_process_env_defaults", lambda: None)
    monkeypatch.setattr(conductor, "keep_bootstrap_sockets_on_loopback", lambda: None)

    def run(platform):
        monkeypatch.setattr(conductor, "current_platform", platform)
        spawner = fake_conductor(
            ["w0", "w1"], ["cuda:0", "cuda:0"], model_config={"mps": True}, _mps_requested=True
        )
        conductor.Conductor._launch_workers(spawner)
        return spawner

    def shutdown(spawner):
        spawner._stop_workers = lambda: conductor.Conductor._stop_workers(spawner)
        conductor.Conductor.shutdown(spawner)

    run.started = started
    run.shutdown = shutdown
    yield run
    for daemon in daemons:
        daemon.stop()


def test_rocm_runs_an_mps_config_without_a_daemon(launch, monkeypatch, caplog):
    """A deployment with ``mps: true`` starts its workers on ROCm with no daemon,
    one log line, and nothing to stop at shutdown."""
    from mstar.conductor import conductor

    def no_daemon():
        raise AssertionError("an MPS daemon was started on ROCm")

    monkeypatch.setattr(conductor, "MpsDaemon", no_daemon)
    with caplog.at_level(logging.INFO, logger=conductor.__name__):
        spawner = launch(RocmPlatform())
    assert spawner._mps is None
    assert launch.started == [("w0", None), ("w1", None)]
    assert len([r for r in caplog.records if "starts no daemon on RocmPlatform()" in r.getMessage()]) == 1
    launch.shutdown(spawner)
    assert spawner._worker_processes == []


def test_cuda_still_runs_the_workers_under_the_daemon(launch, fake_control):
    spawner = launch(CudaPlatform())
    assert isinstance(spawner._mps, MpsDaemon)
    assert os.path.exists(os.path.join(spawner._mps.client_env["CUDA_MPS_PIPE_DIRECTORY"], "daemon"))
    assert launch.started == [("w0", spawner._mps.client_env), ("w1", spawner._mps.client_env)]


def test_cuda_shutdown_stops_the_daemon_the_launch_started(launch, fake_control):
    spawner = launch(CudaPlatform())
    proc, directory = spawner._mps._proc, spawner._mps.directory
    launch.shutdown(spawner)
    assert spawner._worker_processes == []
    assert proc.poll() == 0  # quit through the pipe, not killed by the fixture
    assert not os.path.exists(directory)


@pytest.mark.parametrize("platform", [XpuPlatform(), CpuPlatform()], ids=repr)
def test_other_platforms_still_refuse_mps(launch, platform):
    with pytest.raises(ValueError, match=REFUSAL):
        launch(platform)
    assert launch.started == []


@pytest.mark.parametrize("answer", ["mps", "native", None])
@pytest.mark.parametrize("vendor", [CudaPlatform, RocmPlatform, XpuPlatform], ids=lambda p: p.__name__)
def test_the_launch_follows_the_platforms_gpu_sharing_whatever_its_vendor(launch, fake_control, vendor, answer):
    """What ``mps: true`` does comes from ``Platform.gpu_sharing`` alone: a daemon
    for ``"mps"``, none for ``"native"``, a refusal for None."""
    platform = type(vendor.__name__, (vendor,), {"gpu_sharing": lambda self: answer})()
    if answer is None:
        with pytest.raises(ValueError, match=REFUSAL):
            launch(platform)
    else:
        assert (launch(platform)._mps is not None) == (answer == "mps")
    assert len(launch.started) == (0 if answer is None else 2)


def test_the_daemon_runs_in_its_own_directory_until_stopped(fake_control, tmp_path):
    mps = MpsDaemon(str(tmp_path / "mps"))
    mps.start()
    pipe = mps.client_env["CUDA_MPS_PIPE_DIRECTORY"]
    assert pipe.startswith(str(tmp_path / "mps"))
    assert os.path.exists(os.path.join(pipe, "daemon"))
    proc = mps._proc

    mps.stop()
    assert proc.poll() == 0  # quit through the pipe, not killed
    assert not os.path.exists(tmp_path / "mps")
    mps.stop()  # idempotent: shutdown can run twice


def test_the_daemon_sees_the_host_devices_and_clients_index_its_list(fake_control, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    mps = MpsDaemon(str(tmp_path / "a"))
    mps.start()
    pipe = mps.client_env["CUDA_MPS_PIPE_DIRECTORY"]
    with open(os.path.join(pipe, "visible")) as f:
        assert f.read().strip() == "2,5"
    assert mps.client_env["CUDA_VISIBLE_DEVICES"] == "0,1"
    mps.stop()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert "CUDA_VISIBLE_DEVICES" not in MpsDaemon(str(tmp_path / "b")).client_env


def test_a_daemon_that_does_not_come_up_is_an_error(fake_control, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MPS_FAIL", "1")
    with pytest.raises(RuntimeError, match="did not come up"):
        MpsDaemon(str(tmp_path / "mps")).start(timeout_s=5)


def test_no_control_binary_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="nvidia-cuda-mps-control"):
        MpsDaemon(str(tmp_path / "mps")).start()


def test_a_daemon_that_ignores_quit_is_killed_and_its_directory_removed(fake_control, tmp_path, monkeypatch):
    mps = MpsDaemon(str(tmp_path / "mps"))
    mps.start()
    proc = mps._proc
    monkeypatch.setenv("FAKE_MPS_IGNORE_QUIT", "1")
    mps.stop(timeout_s=0.5)
    assert proc.poll() is not None
    assert not os.path.exists(tmp_path / "mps")


def test_a_control_command_that_hangs_fails_cleanly(fake_control, tmp_path, monkeypatch):
    """A hung control client is a failed command, not an exception that
    leaves the daemon running and its directory behind."""
    real_run = subprocess.run

    def run(*args, **kwargs):
        kwargs["timeout"] = 0.2
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("FAKE_MPS_HANG", "1")
    mps = MpsDaemon(str(tmp_path / "mps"))
    with pytest.raises(RuntimeError, match="did not come up"):
        mps.start(timeout_s=1)
    assert mps._proc is None
    assert not os.path.exists(tmp_path / "mps")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the parent-death signal is Linux's")
def test_the_daemon_does_not_outlive_a_killed_conductor(fake_control, tmp_path):
    pid_file = tmp_path / "pid"
    conductor = subprocess.Popen([sys.executable, "-c", f"""
import time
from mstar.conductor.mps import MpsDaemon
mps = MpsDaemon({str(tmp_path / "mps")!r})
mps.start()
open({str(pid_file)!r}, "w").write(str(mps._proc.pid))
time.sleep(120)
"""])
    try:
        deadline = time.monotonic() + 60
        while not (pid_file.exists() and pid_file.read_text()):
            assert time.monotonic() < deadline, "the daemon did not start"
            time.sleep(0.05)
        daemon = int(pid_file.read_text())
        conductor.send_signal(signal.SIGKILL)
        conductor.wait()
        deadline = time.monotonic() + 10
        while True:
            try:
                os.kill(daemon, 0)
            except ProcessLookupError:
                break
            # reaped by init once it exits; a zombie still answers kill(0)
            if _is_zombie(daemon):
                break
            assert time.monotonic() < deadline, "the MPS daemon outlived the conductor"
            time.sleep(0.05)
    finally:
        conductor.kill()


def _is_zombie(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return False
