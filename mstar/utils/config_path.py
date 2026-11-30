"""Finding a deployment config: a path, or the name of a config M* ships.

A pip install has no ``configs/`` folder: setup.py copies ``configs/*.yaml`` into the package as
``mstar/default_configs/``, and a checkout keeps them in ``<repo>/configs/``. So ``--config configs/kokoro.yaml``,
the form the docs use, finds the shipped file from a working directory that has no such file.
"""

from __future__ import annotations

import os
from pathlib import Path

from mstar.graph.runtime.utils import CHECKOUT_RUST, is_mstar_rust_crate


def checkout_configs() -> Path | None:
    """A checkout's ``configs/``, or None for an installed package."""
    return CHECKOUT_RUST.parent / "configs" if is_mstar_rust_crate(CHECKOUT_RUST) else None


def shipped_config(name: str) -> str | None:
    """The config M* ships as ``name`` (``kokoro.yaml``), or None."""
    try:
        from importlib.resources import files

        packaged = files("mstar.default_configs") / name
        if packaged.is_file():
            return str(packaged)
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        pass
    # a checkout's default_configs/ holds only its marker
    configs = checkout_configs()
    if configs is not None and (configs / name).is_file():
        return str(configs / name)
    return None


def resolve_config_path(path: str) -> str | None:
    """Prefer the local entry. Only a missing YAML name can select a shipped config."""
    try:
        # A dangling link belongs to the deployment, and lookup errors must reach the launcher.
        os.lstat(path)
    except FileNotFoundError:
        # Keep the final component empty when the caller supplied a trailing slash.
        parent, name = os.path.split(path)
        if parent and os.path.islink(parent) and not os.path.exists(parent):
            return None  # a deployment's configs/ link whose target is gone: its error, not a shipped config
        if Path(name).suffix == ".yaml" and Path(parent) in (Path("."), Path("configs")):
            return shipped_config(name)
        return None
    return path
