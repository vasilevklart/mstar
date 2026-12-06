"""NCCL's and Gloo's sockets stay on loopback in a single-host deployment (#529).

``init_process_group`` and the per-group ``new_group`` calls open NCCL's
bootstrap and proxy listeners and Gloo's pair listeners separately from the
rendezvous store. Unset, NCCL picks a routable interface and Gloo binds the
address the hostname resolves to, and they stay open while the deployment
runs. Every worker runs on the conductor's host, so the conductor points them
at ``lo`` unless the user chose an interface (or, for NCCL, a family).
"""

import json
import multiprocessing
import os
import pathlib
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from mstar.conductor import conductor
from mstar.distributed.loopback import keep_bootstrap_sockets_on_loopback, ranks_span_hosts

_LOOPBACK = {"127.0.0.1", "::1"}
_SOCKET_VARIABLES = ("NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY", "GLOO_SOCKET_IFNAME")
_LAUNCHER_VARIABLES = (
    "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "SLURM_STEP_NUM_NODES",
)


@pytest.fixture
def clean_env(monkeypatch):
    # setenv first so the undo restores the original value even after the
    # code under test writes os.environ itself
    for key in _SOCKET_VARIABLES:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


def test_unset_defaults_to_loopback(clean_env):
    keep_bootstrap_sockets_on_loopback()
    assert os.environ["NCCL_SOCKET_IFNAME"] == "lo"
    assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"


def test_a_user_set_interface_wins(clean_env, monkeypatch):
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "eth1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth2")
    keep_bootstrap_sockets_on_loopback()
    assert os.environ["NCCL_SOCKET_IFNAME"] == "eth1"
    assert os.environ["GLOO_SOCKET_IFNAME"] == "eth2"


def test_a_user_set_family_leaves_the_nccl_interface_alone(clean_env, monkeypatch):
    monkeypatch.setenv("NCCL_SOCKET_FAMILY", "AF_INET6")
    keep_bootstrap_sockets_on_loopback()
    assert "NCCL_SOCKET_IFNAME" not in os.environ
    assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"


def test_the_conductor_sets_it_before_spawning_workers(clean_env, monkeypatch):
    """A spawned worker inherits the parent's environment at ``start``."""
    seen = []

    class Process:
        def __init__(self, **kwargs):
            pass

        def start(self):
            seen.append((os.environ.get("NCCL_SOCKET_IFNAME"), os.environ.get("GLOO_SOCKET_IFNAME")))

    monkeypatch.setattr(conductor, "mp", SimpleNamespace(get_context=lambda method: SimpleNamespace(Process=Process)))
    monkeypatch.setattr(conductor, "atexit", SimpleNamespace(register=lambda fn: None))
    workers = ["w0", "w1"]
    spawner = SimpleNamespace(
        _sorted_ranks=[0, 1], worker_ids=workers, _worker_processes=[],
        _per_worker_graphs=dict.fromkeys(workers), per_worker_sharding_config=dict.fromkeys(workers),
        parallel_config=SimpleNamespace(per_worker_config=dict.fromkeys(workers)),
        model_config={}, _all_worker_graph_ids_to_graph_walks={}, _all_worker_graph_ids_to_nodes={},
        _all_worker_graph_ids_to_dyn_loops={}, _all_worker_graph_ids_to_instances={},
        hostname="localhost", socket_path_prefix="/tmp/x",
        _dist_init_method="", model=None, enable_nvtx=False, enable_prof=False, device_type="cuda",
        _worker_devices=["cuda:0", "cuda:1"], log_level="INFO", tensor_comm_protocol=None, tcp_transfer_device="",
        _status_interval_s=None,
        _mps_requested=False, _mps=None, _declaration_digests={},
        shutdown=None,
    )
    conductor.Conductor._launch_workers(spawner)
    assert seen == [("lo", "lo"), ("lo", "lo")]


def _decode(hex_addr: str, v6: bool) -> str:
    addr, port = hex_addr.split(":")
    raw = bytes.fromhex(addr)
    # /proc/net/tcp{,6} prints the address as native-endian 32-bit words
    raw = b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))
    return f"{socket.inet_ntop(socket.AF_INET6 if v6 else socket.AF_INET, raw)}:{int(port, 16)}"


def _own_listeners() -> list[str]:
    """``addr:port`` of every TCP socket this process listens on."""
    inodes = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            link = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if link.startswith("socket:["):
            inodes.add(link[len("socket:["):-1])
    found = []
    for path, v6 in (("/proc/net/tcp", False), ("/proc/net/tcp6", True)):
        with open(path) as f:
            for line in f.read().splitlines()[1:]:
                cols = line.split()
                if cols[3] == "0A" and cols[9] in inodes:  # 0A: LISTEN
                    found.append(_decode(cols[1], v6))
    return found


def _rank(rank: int, store_port: int, backend: str, queue) -> None:
    import torch.distributed as dist

    kwargs = {}
    if backend == "nccl":
        torch.cuda.set_device(rank)
        kwargs["device_id"] = torch.device("cuda", rank)
    store = dist.TCPStore("127.0.0.1", store_port, 2, is_master=False)
    dist.init_process_group(backend, store=store, world_size=2, rank=rank, **kwargs)
    device = "cuda" if backend == "nccl" else "cpu"
    x = torch.ones(1, device=device)
    dist.all_reduce(x)
    # the CPU side group each TP/SP group gets (mstar.distributed.communication)
    cpu_group = dist.new_group(ranks=[0, 1], backend="gloo", use_local_synchronization=True)
    y = torch.ones(1)
    dist.all_reduce(y, group=cpu_group)
    queue.put((rank, x.item() + y.item(), _own_listeners()))
    dist.barrier()
    dist.destroy_process_group()


def _run_two_ranks(backend: str) -> None:
    import torch.distributed as dist

    keep_bootstrap_sockets_on_loopback()
    # The store listens before the ranks spawn: a port probed free and closed
    # could be taken by another test before rank 0 bound it.
    store = dist.TCPStore("127.0.0.1", 0, 2, is_master=True, wait_for_workers=False)
    store_port = store.port
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(r, store_port, backend, queue)) for r in range(2)]
    for p in procs:
        p.start()
    results = sorted(queue.get(timeout=300) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    for rank, total, listeners in results:
        assert total == 4.0
        assert listeners, f"rank {rank}: no listener found"
        hosts = {a.rsplit(":", 1)[0] for a in listeners}
        assert hosts <= _LOOPBACK, f"rank {rank} listens on {listeners}"


def test_gloo_listens_on_loopback_only(clean_env):
    _run_two_ranks("gloo")


def _fresh_session(**launcher: str) -> dict:
    """A pytest session of its own, started with none of the socket variables and ``launcher``'s
    environment, in a process where torch doesn't import, over a test outside test/modular (no
    conductor runs, no test/modular conftest loads): the socket variables once its conftests have
    run, after it passed."""
    script = (
        "import json, os, sys\n"
        "sys.modules['torch'] = None  # a session that needs no torch runs without it\n"
        "import pytest\n"
        "code = pytest.main(['-q', '-p', 'no:cacheprovider', 'benchmark/worker_phases/test_phases.py'])\n"
        f"print(json.dumps([int(code), {{k: os.environ.get(k) for k in {_SOCKET_VARIABLES!r}}}]))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in (*_SOCKET_VARIABLES, *_LAUNCHER_VARIABLES)}
    env.pop("PYTEST_ADDOPTS", None)
    env.update(launcher, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=pathlib.Path(__file__).resolve().parents[2], env=env,
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert done.stdout.strip(), done.stderr
    code, values = json.loads(done.stdout.strip().splitlines()[-1])
    assert code == 0, done.stdout + done.stderr
    return values


@pytest.mark.parametrize("launcher", [
    {},
    # torchrun's two ranks on this host
    {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1"},
])
def test_a_session_starts_with_the_conductors_default(launcher):
    """Ranks a test spawns itself reach each other wherever the hostname resolves: the repo's
    conftest.py gives every session the conductor's default before any test runs, whichever
    directories it collects."""
    values = _fresh_session(**launcher)
    assert values == {"NCCL_SOCKET_IFNAME": "lo", "NCCL_SOCKET_FAMILY": None, "GLOO_SOCKET_IFNAME": "lo"}


@pytest.mark.parametrize("launcher", [
    # torchrun over two nodes, one rank each (an MSTAR_TEST_TP run of a model's tests)
    {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1"},
    # a master another host runs (TEST-NET-3, never this host's)
    {"WORLD_SIZE": "2", "MASTER_ADDR": "203.0.113.7"},
])
def test_a_session_whose_group_spans_hosts_keeps_their_interfaces(launcher):
    """A session a launcher started as one rank of a group across hosts reaches the others only
    over a routable interface, so its conftest sets none of the variables."""
    values = _fresh_session(**launcher)
    assert values == dict.fromkeys(_SOCKET_VARIABLES)


def _own_address() -> str:
    """This host's address on its route out (UDP's connect picks it and sends nothing)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # TEST-NET-1
            return probe.getsockname()[0]
    except OSError:
        pytest.skip("no route off this host")


@pytest.mark.parametrize("env, spans", [
    ({}, False),
    ({"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8", "MASTER_ADDR": "localhost"}, False),
    # torchrun --standalone: one host, whatever its FQDN resolves to
    ({"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8", "MASTER_ADDR": "203.0.113.7"}, False),
    ({"MASTER_ADDR": "::1"}, False),
    ({"WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "8", "MASTER_ADDR": "127.0.0.1"}, True),
    ({"MASTER_ADDR": "203.0.113.7"}, True),
    # an srun step over two nodes, on the master's
    ({"WORLD_SIZE": "4", "MASTER_ADDR": "127.0.0.1", "SLURM_STEP_NUM_NODES": "2"}, True),
    ({"WORLD_SIZE": "4", "MASTER_ADDR": "127.0.0.1", "SLURM_STEP_NUM_NODES": "1"}, False),
])
def test_ranks_span_hosts(env, spans):
    assert ranks_span_hosts(env) is spans


def test_a_master_at_this_hosts_own_address_is_this_host():
    """Not loopback, so the check asks the routes."""
    assert ranks_span_hosts({"MASTER_ADDR": _own_address()}) is False


def test_torchrun_standalone_is_one_host():
    """``--standalone`` sets ``MASTER_ADDR`` to the FQDN; its sizes say every rank is here."""
    assert ranks_span_hosts({"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8", "MASTER_ADDR": socket.getfqdn()}) is False


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 CUDA GPUs")
def test_nccl_bootstrap_listens_on_loopback_only(clean_env):
    _run_two_ranks("nccl")
