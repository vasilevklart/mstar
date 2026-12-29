import tomllib
from pathlib import Path

# A checkout's rust/, beside its mstar/ package. An installed wheel has none.
CHECKOUT_RUST = Path(__file__).resolve().parents[3] / "rust"

# The newest arguments the runtime passes ``GraphRuntime.begin_postprocess`` on every step
_POSTPROCESS_ARGS = ("token_counts", "token_len", "inline_len")


def require_rust_extension(rust_dir: Path = CHECKOUT_RUST) -> None:
    """Raise, saying how to get it, if the ``mstar_rust`` extension is missing
    or older than this ``mstar``: in a checkout, built from other sources than
    ``rust_dir``; in an install, which has no sources to compare, without the
    newest arguments the runtime passes it.

    A build from older sources at the same version imports fine and then fails
    mid-request. Each worker checks its own host's build.
    """
    try:
        import mstar_rust
    except ImportError as e:
        raise ImportError(
            "The graph runtime needs the mstar_rust extension, which this environment "
            "does not have. The Linux wheels of mstar-ai on PyPI carry it; from a "
            "checkout, build it with `maturin develop --release -m rust/Cargo.toml` "
            "(see docs/mintlify/installation.mdx#rust)."
        ) from e
    if not is_mstar_rust_crate(rust_dir):
        takes = getattr(mstar_rust.GraphRuntime.begin_postprocess, "__text_signature__", None) or ""
        if missing := [name for name in _POSTPROCESS_ARGS if name not in takes]:
            raise ImportError(
                f"The mstar_rust build at {mstar_rust.__file__} is older than this mstar: its "
                f"GraphRuntime.begin_postprocess doesn't take {', '.join(missing)}. If a leftover build is "
                "shadowing the mstar-ai wheel's copy, `pip uninstall mstar-rust`; otherwise upgrade mstar-ai, or "
                "rebuild from this version's sources with `maturin develop --release -m rust/Cargo.toml`."
            )
        return
    # Content, not mtimes: a branch switch or stash pop that rewrites a file
    # unchanged leaves the build valid.
    built = getattr(mstar_rust, "BUILD_SOURCE_HASH", None)
    if built is None:
        problem = "predates the source check"
    else:
        current = mstar_rust.source_hash(str(rust_dir))
        if current == built:
            return
        problem = f"was built from sources hashing to {built}, but {rust_dir} hashes to {current}"
    # The touch makes cargo rerun build.rs and so recompile the crate. Cargo
    # goes by mtimes, so without it sources copied in with older ones (`cp -p`,
    # `rsync -a`, tar) are not rebuilt and this repeats.
    raise ImportError(
        f"The mstar_rust build at {mstar_rust.__file__} {problem}. Rebuild it with "
        f"`touch {rust_dir / 'build.rs'} && maturin develop --release -m {rust_dir / 'Cargo.toml'}`."
    )


def is_mstar_rust_crate(rust_dir: Path) -> bool:
    """Whether ``rust_dir`` is this project's crate, i.e. ``mstar`` runs from a checkout."""
    try:
        with open(rust_dir / "Cargo.toml", "rb") as f:
            return tomllib.load(f).get("lib", {}).get("name") == "mstar_rust"
    except (OSError, tomllib.TOMLDecodeError):
        return False
