"""Check for the Rust extension before a CLI launch imports the server.

A same-version ``pip install -U mstar-ai`` leaves the pure-Python wheel in place.
"""

from __future__ import annotations

import importlib.metadata
from importlib.util import find_spec

from mstar.graph.runtime.utils import CHECKOUT_RUST, is_mstar_rust_crate


def why_it_cannot_serve() -> str | None:
    """Explain how to reinstall a serving wheel. Checkouts have their own build hints."""
    if find_spec("mstar_rust") is not None or is_mstar_rust_crate(CHECKOUT_RUST):
        return None

    try:
        version = importlib.metadata.version("mstar-ai")
    except importlib.metadata.PackageNotFoundError:
        reinstall = (
            "The installed version is unknown. On a matching system, run "
            "`pip install --force-reinstall mstar-ai`."
        )
    else:
        pinned = f"mstar-ai=={version}"
        reinstall = (
            f"On a matching system, run `pip install --force-reinstall --no-deps {pinned}` or "
            f"`uv pip install --reinstall-package mstar-ai --no-deps {pinned}`."
        )
    return (
        "this mstar-ai install has no mstar_rust extension, so it can't serve.\n"
        "mstar-ai's serving wheels are for Linux x86_64 and aarch64 with glibc 2.28 or newer "
        "and CPython 3.12 to 3.14 (not free-threaded). "
        "Elsewhere mstar-ai installs only the client SDK.\n"
        f"{reinstall}"
    )
