"""Where NCCL and Gloo open their bootstrap sockets when every rank runs on one host.

Standard library only: the repo's conftest.py applies this in every test session, including
sessions run without torch.
"""

import ipaddress
import os
import socket
from collections.abc import Mapping


def keep_bootstrap_sockets_on_loopback() -> None:
    """Have NCCL and Gloo open their sockets on loopback, unless the user
    picked an interface (or, for NCCL, an address family).

    Unset, NCCL listens on a routable interface and Gloo on whatever address
    the hostname resolves to (a pod or container IP), for as long as the
    process group lives. For ranks that all run on this host (a deployment's
    workers, which the conductor spawns, or a test's), loopback reaches every
    one; a launcher that places ranks on other hosts must not call this. Data
    between GPUs on one host goes over NVLink, PCIe P2P or SHM either way.
    """
    if "NCCL_SOCKET_IFNAME" not in os.environ and "NCCL_SOCKET_FAMILY" not in os.environ:
        os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")


def ranks_span_hosts(env: Mapping[str, str] = os.environ) -> bool:
    """Whether a launcher put this process in a group whose ranks run on other hosts too. Those
    ranks reach each other only over a routable interface, never loopback.

    torchrun says so itself: ``WORLD_SIZE`` above ``LOCAL_WORLD_SIZE``, whatever ``MASTER_ADDR``
    holds (on one host, ``--standalone`` sets it to the FQDN, which may resolve anywhere).
    Without both, a Slurm step over several nodes spans hosts, as does a ``MASTER_ADDR`` that
    isn't this host."""
    try:
        return int(env["WORLD_SIZE"]) > int(env["LOCAL_WORLD_SIZE"])
    except (KeyError, ValueError):
        pass
    try:
        if int(env["SLURM_STEP_NUM_NODES"]) > 1:
            return True
    except (KeyError, ValueError):
        pass
    master = env.get("MASTER_ADDR")
    return bool(master) and not _is_this_host(master)


def _is_this_host(name: str) -> bool:
    """``name`` resolves, and only to loopback or to this host's own addresses: ones the kernel
    routes to through loopback, so a socket connected to one sends from it. Asking the routes
    sends nothing, and binding isn't a test (``ip_nonlocal_bind`` lets a socket bind any
    address). A name that doesn't resolve, or an address with no route, counts as another host's."""
    try:
        resolved = socket.getaddrinfo(name, None, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    for family, _, _, _, address in resolved:
        ip = ipaddress.ip_address(address[0].split("%")[0])
        if ip.is_loopback:
            continue
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                # UDP's connect only picks the route; port 9 (discard), the rest of the address (an
                # IPv6 scope) as resolved
                probe.connect((address[0], 9, *address[2:]))
                source = ipaddress.ip_address(probe.getsockname()[0].split("%")[0])
        except OSError:
            return False
        if source != ip:
            return False
    return True
