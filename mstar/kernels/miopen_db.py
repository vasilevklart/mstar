"""MIOpen's tuning databases shipped per chip and MIOpen build, and the seeding of MIOpen's user
databases from them.

On ROCm torch runs every convolution through MIOpen's find, which picks a solver for each new
conv problem by timing the ones that apply. MIOpen keeps what it learns in two user databases,
text files of one ``key=value`` record per conv problem:

- the find-db (``*.ufdb.txt``): the solvers its find timed, with their times. A find that has the
  problem's record takes its fastest solver and times nothing.
- the perf-db (``*.udb.txt``): each solver's tuned parameters. Only the exhaustive search
  (``torch.backends.cudnn.benchmark`` on ROCm) writes it, seconds per problem and hours for a
  model with thousands; a solver with no record runs at its default parameters.

MIOpen names both files for the device and its own build (:func:`db_basename`,
:func:`miopen_db_version`), as ``gfx942130.HIP.3_5_1_dabb6df2b9.udb.txt`` for a gfx942 with 0x130
= 304 CUs (MI300X, MI325X) under MIOpen 3.5.1 built from ``dabb6df2b9`` (torch 2.12.1's ROCm 7.2
wheel), and reads only the files named for itself. ``tables/miopen/`` holds such files, written by
the exhaustive search on the chip they are named for over the conv problems of Kokoro's shipped
config, so a start seeded from them runs the tuned kernels without the hours of search.

:func:`seed_user_db` adds a table's records to MIOpen's user databases, only for the problems
those lack: a record the user's MIOpen wrote is never replaced.
"""

from __future__ import annotations

import fcntl
import functools
import logging
import mmap
import os
import re
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

TABLE_DIR = Path(__file__).parent / "tables" / "miopen"
KINDS = ("ufdb", "udb")
# how a MIOpen build names its databases: "<backend>.<major>_<minor>_<patch>_<git hash>"
_VERSION = re.compile(rb"\0((?:HIP|OpenCL)\.\d+_\d+_\d+_[0-9A-Za-z]*)\0")


def db_basename(arch: str, compute_units: int) -> str:
    """MIOpen's name for a device's databases: the arch, then the CU count, in decimal after
    ``_`` up to 64 CUs and in hex beyond (``gfx942`` with 304 CUs is ``gfx942130``, with 38
    ``gfx942_38``)."""
    if compute_units <= 64:
        return f"{arch}_{compute_units}"
    return f"{arch}{compute_units:x}"


def user_db_dir() -> Path:
    """Where MIOpen keeps its user databases: ``MIOPEN_USER_DB_PATH``, else its default,
    ``~/.config/miopen``."""
    return Path(os.environ.get("MIOPEN_USER_DB_PATH") or "~/.config/miopen").expanduser()


def loaded_miopen() -> Path | None:
    """The libMIOpen this process has mapped (torch's own, in a ROCm wheel), or None."""
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.rstrip("\n").split(maxsplit=5)[-1]
                if os.path.basename(path).startswith("libMIOpen.so"):
                    return Path(path)
    except OSError:
        pass
    return None


@functools.cache
def miopen_db_version(lib: Path | None = None) -> str | None:
    """The build string MIOpen puts in its user databases' names (``HIP.3_5_1_dabb6df2b9``), read
    from ``lib`` (default: the libMIOpen this process loaded); None when there is none to read."""
    lib = lib or loaded_miopen()
    if lib is None:
        return None
    try:
        with open(lib, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            # in the library's read-only data, about 30 MB into torch's 1 GB libMIOpen.so
            for prefix in (b"\0HIP.", b"\0OpenCL."):
                at = mm.find(prefix)
                while at != -1:
                    if m := _VERSION.match(mm[at:at + 64]):
                        return m.group(1).decode()
                    at = mm.find(prefix, at + 1)
    except (OSError, ValueError):
        pass
    return None


def _keys(data: bytes) -> set[bytes]:
    return {line.partition(b"=")[0] for line in data.splitlines() if b"=" in line}


def merge_missing(table: Path, user: Path) -> tuple[int, int]:
    """Append to ``user`` the records of ``table`` whose key it lacks; returns (added, records in
    the table). The file is created if missing and appended to in one write under an exclusive
    ``flock``, so starts seeding at once add each record once, and nothing in it is rewritten."""
    records: dict[bytes, bytes] = {}
    for line in table.read_bytes().splitlines(keepends=True):
        key, sep, _ = line.partition(b"=")
        if sep and key not in records:
            records[key] = line if line.endswith(b"\n") else line + b"\n"
    user.parent.mkdir(parents=True, exist_ok=True)
    with open(user, "a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        have = f.read()
        present = _keys(have)
        add = b"".join(line for key, line in records.items() if key not in present)
        if add:
            if have and not have.endswith(b"\n"):
                add = b"\n" + add
            os.write(f.fileno(), add)  # O_APPEND: after anything MIOpen appended meanwhile
    return len(records.keys() - present), len(records)


def seed_user_db(device: torch.device | int | None = None, table_dir: Path = TABLE_DIR) -> dict[str, int] | None:
    """Add the shipped table for ``device`` and the loaded MIOpen build to MIOpen's user
    databases (:func:`merge_missing`, per kind). Logs one line, what it added or why no table
    applies, and returns the records added per kind, or None. A file it can't read or write is
    logged, not raised: the start then runs MIOpen's find as it would without a table."""
    props = torch.cuda.get_device_properties(device)
    base = db_basename(props.gcnArchName.split(":")[0], props.multi_processor_count)
    version = miopen_db_version()
    if version is None:
        logger.info("MIOpen: no build string found in %s, so no shipped tuning table applies", loaded_miopen())
        return None
    name = f"{base}.{version}"
    tables = {kind: table_dir / f"{name}.{kind}.txt" for kind in KINDS}
    if not all(path.is_file() for path in tables.values()):
        shipped = sorted({path.name.rsplit(".", 2)[0] for path in table_dir.glob("*.txt")})
        logger.info(
            "MIOpen: no shipped tuning table for %s (shipped: %s); its find times each new conv "
            "problem's solvers at their default parameters", name, ", ".join(shipped) or "none",
        )
        return None
    user = user_db_dir()
    try:
        counts = {kind: merge_missing(path, user / path.name) for kind, path in tables.items()}
    except OSError as e:
        logger.warning("MIOpen: could not add the shipped %s table to the user db at %s: %s", name, user, e)
        return None
    logger.info(
        "MIOpen: added %s from the shipped %s table to the user db at %s",
        " and ".join(f"{added} of {total} {kind} records" for kind, (added, total) in counts.items()), name, user,
    )
    return {kind: added for kind, (added, _) in counts.items()}
