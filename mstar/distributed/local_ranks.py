"""Ranks started on this host: a deployment's workers, which the conductor starts, and the ranks a
test starts itself. Both launch through here.

They start with NCCL's and Gloo's sockets on loopback, unless the user chose an interface (or, for
NCCL, an address family). Unset, NCCL listens on a routable interface and Gloo on the address the
hostname resolves to (a pod or container IP), for as long as the ranks run; on some hosts that is
an interface's link-local IPv6 address the ranks can't reach, and they wait for each other until
they are killed. Every rank started here runs on this host, so loopback reaches all of them; data
between GPUs on one host goes over NVLink, PCIe P2P or SHM either way.

The default holds for the processes started inside ``bootstrap_sockets_on_loopback`` or from
``rank_context``, and the parent's environment is as it was after. Every launch in test/ and
mstar/model/*/tests goes through one of them (test/modular/test_nccl_loopback.py checks). A
launcher that places ranks on other hosts (torchrun across nodes) doesn't start them here, and
keeps whatever interfaces it was given.

Standard library only: a rank from ``rank_context`` imports this module to unpickle its process.
"""

import contextlib
import multiprocessing.context
import os

# what the default reads; it writes only the first and the last
SOCKET_VARIABLES = ("NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY", "GLOO_SOCKET_IFNAME")


def _loopback_defaults() -> dict[str, str]:
    """The socket variables the user left to the default, each set to ``lo``: NCCL's interface
    unless an interface or a family was chosen, and Gloo's unless one was chosen."""
    defaults = {}
    if "NCCL_SOCKET_IFNAME" not in os.environ and "NCCL_SOCKET_FAMILY" not in os.environ:
        defaults["NCCL_SOCKET_IFNAME"] = "lo"
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        defaults["GLOO_SOCKET_IFNAME"] = "lo"
    return defaults


@contextlib.contextmanager
def bootstrap_sockets_on_loopback():
    """The loopback default for processes started inside; after, the environment as it was."""
    defaults = _loopback_defaults()
    os.environ.update(defaults)
    try:
        yield
    finally:
        for key in defaults:  # each was unset before
            os.environ.pop(key, None)


class _RankProcess(multiprocessing.context.SpawnProcess):
    def start(self):
        with bootstrap_sockets_on_loopback():
            super().start()


class _RankContext(multiprocessing.context.SpawnContext):
    Process = _RankProcess

    def get_context(self, method=None):
        # asked for its spawn context, it gives itself: processes from that start on loopback too
        return self if method in (None, "spawn") else super().get_context(method)


def rank_context() -> multiprocessing.context.SpawnContext:
    """``multiprocessing.get_context("spawn")``, whose processes start inside
    ``bootstrap_sockets_on_loopback``."""
    return _RankContext()
