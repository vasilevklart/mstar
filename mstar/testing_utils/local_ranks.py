"""Ranks a test starts itself, all on this host, as the conductor starts a deployment's workers.

They start with the conductor's default: NCCL and Gloo on loopback, unless the developer chose an
interface (or, for NCCL, an address family). Unset, Gloo binds the address the hostname resolves
to, which on some hosts (an interface's link-local IPv6 address) the ranks can't reach, and they
wait for each other until the test is killed. Every such launch in test/ and mstar/model/*/tests
spawns inside ``bootstrap_sockets_on_loopback`` or takes its processes from ``rank_context``
(test/modular/test_nccl_loopback.py checks). When the launch returns (right after start for a
``rank_context`` process or an unjoined spawn, after the ranks exit for a joined one), the
parent's variables are as they were.

A group a launcher starts (torchrun), on one host or several, doesn't start here, and keeps
whatever interfaces it was given.
"""

import contextlib
import multiprocessing.context
import os

SOCKET_VARIABLES = ("NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY", "GLOO_SOCKET_IFNAME")


@contextlib.contextmanager
def bootstrap_sockets_on_loopback():
    """The conductor's default (``keep_bootstrap_sockets_on_loopback``) for processes started
    inside; after, the three variables as they were."""
    # here, not at the top: a rank from rank_context imports this module to unpickle its process
    from mstar.conductor.conductor import keep_bootstrap_sockets_on_loopback

    saved = {key: os.environ.get(key) for key in SOCKET_VARIABLES}
    keep_bootstrap_sockets_on_loopback()
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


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
