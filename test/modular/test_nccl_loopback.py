"""NCCL's and Gloo's sockets stay on loopback in a single-host deployment (#529).

``init_process_group`` and the per-group ``new_group`` calls open NCCL's
bootstrap and proxy listeners and Gloo's pair listeners separately from the
rendezvous store. Unset, NCCL picks a routable interface and Gloo binds the
address the hostname resolves to, and they stay open while the deployment
runs. Every worker runs on the conductor's host, so the conductor starts them
with ``lo`` unless the user chose an interface (or, for NCCL, a family). The
ranks a test starts itself start the same way, through the same module
(``mstar.distributed.local_ranks``).
"""

import ast
import collections
import ipaddress
import json
import multiprocessing.context
import os
import pathlib
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from mstar.conductor import conductor
from mstar.distributed.local_ranks import SOCKET_VARIABLES, bootstrap_sockets_on_loopback, rank_context

_LOOPBACK = {"127.0.0.1", "::1"}
_REPO = pathlib.Path(__file__).resolve().parents[2]
_ON_LOOPBACK = {"NCCL_SOCKET_IFNAME": "lo", "NCCL_SOCKET_FAMILY": None, "GLOO_SOCKET_IFNAME": "lo"}


@pytest.fixture
def clean_env(monkeypatch):
    # setenv first so the undo restores the original value even after the
    # code under test writes os.environ itself
    for key in SOCKET_VARIABLES:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


def test_unset_defaults_to_loopback(clean_env):
    with bootstrap_sockets_on_loopback():
        assert os.environ["NCCL_SOCKET_IFNAME"] == "lo"
        assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"


def test_a_user_set_interface_wins(clean_env, monkeypatch):
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "eth1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth2")
    with bootstrap_sockets_on_loopback():
        assert os.environ["NCCL_SOCKET_IFNAME"] == "eth1"
        assert os.environ["GLOO_SOCKET_IFNAME"] == "eth2"


def test_a_user_set_family_leaves_the_nccl_interface_alone(clean_env, monkeypatch):
    monkeypatch.setenv("NCCL_SOCKET_FAMILY", "AF_INET6")
    with bootstrap_sockets_on_loopback():
        assert "NCCL_SOCKET_IFNAME" not in os.environ
        assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"


@pytest.mark.parametrize("chosen", [{}, {"NCCL_SOCKET_FAMILY": "AF_INET6"}, {"GLOO_SOCKET_IFNAME": "eth2"}],
                         ids=["none", "nccl-family", "gloo-interface"])
def test_the_default_sets_only_socket_variables_and_undoes_them(clean_env, monkeypatch, chosen):
    """Whatever the rule comes to write: a variable it left set would reach every rank the tests
    after it start, and one outside ``SOCKET_VARIABLES`` would escape ``clean_env``."""
    for key, value in chosen.items():
        monkeypatch.setenv(key, value)
    before = dict(os.environ)
    with bootstrap_sockets_on_loopback():
        changed = {key for key in {*before, *os.environ} if os.environ.get(key) != before.get(key)}
    assert changed and changed <= set(SOCKET_VARIABLES), changed
    assert dict(os.environ) == before


def test_the_conductor_starts_its_workers_on_loopback(clean_env, monkeypatch):
    """Through ``rank_context``, as the tests start theirs: a spawned worker takes the parent's
    environment at ``start``, and the conductor's own is left as it was."""
    seen = []

    def popen(process):
        seen.append({key: os.environ.get(key) for key in SOCKET_VARIABLES})
        return SimpleNamespace(sentinel=None, poll=lambda: 0)  # exited, when multiprocessing asks

    monkeypatch.setattr(multiprocessing.context.SpawnProcess, "_Popen", staticmethod(popen))
    monkeypatch.setattr(conductor, "apply_process_env_defaults", lambda: None)
    monkeypatch.setattr(conductor, "atexit", SimpleNamespace(register=lambda fn: None))
    before = dict(os.environ)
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
    assert seen == [_ON_LOOPBACK, _ON_LOOPBACK]
    assert dict(os.environ) == before


def _report_sockets(rank: int, prefix: str) -> None:
    pathlib.Path(f"{prefix}{rank}.json").write_text(json.dumps({k: os.environ.get(k) for k in SOCKET_VARIABLES}))


def _sockets_ranks_see(tmp_path) -> list[dict]:
    """The socket variables a rank sees, started each way a test starts its own: ``mp.spawn``
    inside ``bootstrap_sockets_on_loopback``, and a process from ``rank_context``."""
    with bootstrap_sockets_on_loopback():
        mp.spawn(_report_sockets, args=(str(tmp_path / "spawn-"),), nprocs=1)
    process = rank_context().Process(target=_report_sockets, args=(0, str(tmp_path / "process-")))
    process.start()
    try:
        process.join(timeout=120)
    finally:
        if process.is_alive():
            process.kill()
    assert process.exitcode == 0
    return [json.loads((tmp_path / f"{way}-0.json").read_text()) for way in ("spawn", "process")]


def _parents_variables() -> dict:
    return {k: os.environ.get(k) for k in SOCKET_VARIABLES}


def test_the_ranks_a_test_spawns_start_on_loopback(clean_env, tmp_path):
    """With none of the variables set (the case that hangs on a host whose hostname resolves to an
    address the ranks can't reach); and the test's own process is left as it was, for the tests
    after it."""
    assert _sockets_ranks_see(tmp_path) == [_ON_LOOPBACK, _ON_LOOPBACK]
    assert _parents_variables() == dict.fromkeys(SOCKET_VARIABLES)


@pytest.mark.parametrize("chosen, defaulted", [
    ({"NCCL_SOCKET_IFNAME": "eth1", "GLOO_SOCKET_IFNAME": "eth2"}, {}),
    # each library's choice is its own: the other still takes the default
    ({"NCCL_SOCKET_IFNAME": "eth1"}, {"GLOO_SOCKET_IFNAME": "lo"}),
    ({"GLOO_SOCKET_IFNAME": "eth2"}, {"NCCL_SOCKET_IFNAME": "lo"}),
    # NCCL then picks among the family's interfaces
    ({"NCCL_SOCKET_FAMILY": "AF_INET6"}, {"GLOO_SOCKET_IFNAME": "lo"}),
], ids=["interfaces", "nccl-interface", "gloo-interface", "nccl-family"])
def test_a_developers_choice_reaches_the_ranks_a_test_spawns(clean_env, monkeypatch, tmp_path, chosen, defaulted):
    for key, value in chosen.items():
        monkeypatch.setenv(key, value)
    seen = {**dict.fromkeys(SOCKET_VARIABLES), **defaulted, **chosen}
    assert _sockets_ranks_see(tmp_path) == [seen, seen]
    assert _parents_variables() == {**dict.fromkeys(SOCKET_VARIABLES), **chosen}


def test_the_rank_context_is_its_own_spawn_context():
    """So a pool or manager it starts, which asks its context for one, starts on loopback too."""
    context = rank_context()
    assert context.get_context() is context
    assert context.get_context("spawn") is context


# what starts a rank, by the path its import names
_SPAWNS = {f"{module}.{name}" for module in ("torch.multiprocessing", "torch.multiprocessing.spawn")
           for name in ("spawn", "start_processes")}
_PROCESSES = {f"{module}.{name}" for module in ("multiprocessing", "torch.multiprocessing")
              for name in ("get_context", "Process", "Pool")} | {
    "multiprocessing.pool.Pool", "multiprocessing.context.SpawnContext", "concurrent.futures.ProcessPoolExecutor",
}
_HELPER = "mstar.distributed.local_ranks.bootstrap_sockets_on_loopback"
# names in a file's code that mean its processes may form a process group (a file that forms one
# only through a helper it doesn't name isn't caught)
_FORMS_GROUPS = {"init_process_group", "init_dist", "new_group", "TCPStore", "FileStore", "WorkerParallelGroups",
                 "init_device_mesh", "ProcessGroupGloo", "ProcessGroupNCCL"}


def _imported_names(tree: ast.AST) -> dict[str, set[str]]:
    """Each name an import anywhere in the file binds, to the dotted paths it stands for (a
    function's import may bind a name the module's binds to another)."""
    names = collections.defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                names[alias.asname or top].add(alias.name if alias.asname else top)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                names[alias.asname or alias.name].add(f"{node.module}.{alias.name}")
    return names


def _paths_of(node: ast.AST, names: dict[str, set[str]]) -> set[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return set()
    return {".".join([path, *reversed(parts)]) for path in names.get(node.id, ())}


def _rank_launches(path: pathlib.Path) -> tuple[list[str], list[str]]:
    """Where the file starts processes that may be ranks: every one, and those that start without
    the helper. ``mp.spawn`` (or ``start_processes``) must run inside ``bootstrap_sockets_on_loopback``;
    in a file whose code names a group-forming call (``_FORMS_GROUPS``), a ``multiprocessing``
    process must come from ``rank_context``."""
    tree = ast.parse(path.read_text(), str(path))
    names = _imported_names(tree)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    forms_groups = any(
        (node.id if isinstance(node, ast.Name) else node.attr) in _FORMS_GROUPS
        for node in ast.walk(tree) if isinstance(node, (ast.Name, ast.Attribute))
    )

    def in_helper(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.GeneratorExp)):
                return False  # defined in the block, it may run after it
            if isinstance(node, (ast.With, ast.AsyncWith)) and any(
                isinstance(item.context_expr, ast.Call) and _HELPER in _paths_of(item.context_expr.func, names)
                for item in node.items
            ):
                return True
        return False

    launches, bare = [], []
    for node in ast.walk(tree):
        # every use counts, not only a call: a subclass, an alias, a partial
        if not isinstance(node, (ast.Name, ast.Attribute)):
            continue
        if isinstance(parents.get(node), ast.Attribute) and parents[node].value is node:
            continue  # part of a longer name, checked whole
        used = _paths_of(node, names)
        site = f"{path.relative_to(_REPO)}:{node.lineno} {' | '.join(sorted(used))}"
        if used & _SPAWNS:
            launches.append(site)
            if not in_helper(node):
                bare.append(site)
        elif used & _PROCESSES and forms_groups:
            launches.append(site)
            bare.append(site)
    return launches, bare


def test_every_rank_a_test_spawns_starts_on_loopback():
    """A launch that skips the helper gives its ranks no default, and on some hosts they wait for
    each other until the test is killed."""
    files = [*_REPO.glob("test/**/*.py"), *_REPO.glob("mstar/model/*/tests/**/*.py")]
    launches, bare = [], []
    for path in files:
        if any(word in path.read_text() for word in ("multiprocessing", "ProcessPoolExecutor")):
            found, skipped = _rank_launches(path)
            launches += found
            bare += skipped
    # both trees scanned, the guarded launches found
    assert {s.split(":")[0] for s in launches} >= {
        "test/modular/test_sequence_parallel.py", "mstar/model/minimax_h3/tests/test_model.py",
    }, launches
    assert not bare, (
        "start these ranks inside mstar.distributed.local_ranks.bootstrap_sockets_on_loopback() "
        f"(mp.spawn) or from its rank_context() (multiprocessing): {bare}"
    )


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

    # The store listens before the ranks spawn: a port probed free and closed
    # could be taken by another test before rank 0 bound it.
    store = dist.TCPStore("127.0.0.1", 0, 2, is_master=True, wait_for_workers=False)
    store_port = store.port
    ctx = rank_context()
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


def _hostname_resolves_off_loopback() -> bool:
    """Gloo, given no interface, binds the address the hostname resolves to, or loopback if it
    resolves to none."""
    try:
        # as bytes, as Gloo looks it up: a str is IDNA-encoded first, which refuses a 64-character label
        infos = socket.getaddrinfo(socket.gethostname().encode(), None)
    except (OSError, UnicodeError):
        return False
    return any(not ipaddress.ip_address(info[4][0].split("%")[0]).is_loopback for info in infos)


def test_gloo_listens_on_loopback_only(clean_env):
    if not _hostname_resolves_off_loopback():
        pytest.skip("the hostname resolves to loopback, where Gloo listens with or without the default")
    _run_two_ranks("gloo")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 CUDA GPUs")
def test_nccl_bootstrap_listens_on_loopback_only(clean_env):
    _run_two_ranks("nccl")
