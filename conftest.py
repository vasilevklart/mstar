"""What every test session in the repo starts with, whichever directories it collects.

A test that spawns its own ranks (test/modular, mstar/model/*/tests) runs them all on this host, as
the conductor runs a deployment's workers, so the session takes the conductor's default: NCCL and
Gloo on loopback unless the developer chose an interface. Unset, Gloo binds the address the hostname
resolves to, which on some hosts (an interface's link-local IPv6 address) the ranks can't reach, and
they wait for each other until the test is killed. A run whose ranks span hosts names its interfaces,
which this leaves alone.
"""

from mstar.distributed.utils import keep_bootstrap_sockets_on_loopback

keep_bootstrap_sockets_on_loopback()
