"""MIOpen's shipped find tables (``mstar.kernels.miopen_db``) against the real MIOpen on an AMD
GPU: the installed torch's MIOpen build has one and locks its db where M* takes the lock, and a
conv problem a table holds runs on its record, in a fresh process whose start seeds an empty
user db, without MIOpen's find timing it again; as does one MIOpen found in its default dir
before M* had its own, which the first start there takes over into ``$XDG_CACHE_HOME/mstar/miopen``.
"""
import gzip
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mstar.kernels.miopen_db import (
    LOCKED_IN_DB_DIR,
    SEED_VAR,
    TABLE_SUBDIR,
    TABLE_SUFFIX,
    _on_local_fs,
    db_name,
    lock_path,
    miopen_db_version,
    table_path,
)
from mstar.kernels.table import TABLE_DIR, TABLES_ENV
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="needs an AMD GPU")

REPO = Path(__file__).resolve().parents[2]
# a problem of Kokoro's in the gfx942 table, of a size MIOpen's own find-db is unlikely to hold:
# conv1d of [1, 514, 48] by [1024, 514, 3], padding 1
SEEDED = b"514-1-48-1x3-1024-1-48-1-0x1-1x1-1x1-0-NCHW-FP32-F"
_CONV = ('torch.nn.functional.conv1d(torch.randn(1, 514, 48, device="cuda"), '
         'torch.randn(1024, 514, 3, device="cuda"), padding=1)')
# one no table holds (odd sizes): MIOpen's find times it and records it
_ODD = 'torch.nn.functional.conv1d(torch.randn(3, 5, 77, device="cuda"), torch.randn(7, 5, 9, device="cuda"))'

_CONTROL = f"""
import torch
{_CONV}
torch.cuda.synchronize()
"""
_ODD_ONLY = f"""
import torch
{_ODD}
torch.cuda.synchronize()
"""
_RUN = f"""
import logging
import torch
from mstar.kernels.miopen_db import prepare_user_db

logging.basicConfig(level=logging.INFO)   # what it seeded, or why it didn't
assert prepare_user_db(torch.device("cuda", 0)) is None   # a table applies: not an untabled first start
{_CONV}
{_ODD}
torch.cuda.synchronize()
"""
# MIOpen's Info log (MIOPEN_LOG_LEVEL=5): a find that times a problem's solvers, and the solver a
# find returns with its time, which on a find-db hit is the time the record holds
_FIND_START = re.compile(r"Find Start: ([^,\s]+)")
_CHOSEN = re.compile(r"Chosen Algorithm: (\S+) , \d+, (\S+)")


def _records(data: bytes) -> dict[bytes, bytes]:
    return {line.partition(b"=")[0]: line for line in data.splitlines() if b"=" in line}


def _timings(record: bytes) -> list[tuple[str, float]]:
    """A find-db record's solvers and times: ``key=Solver:time,workspace,algo;...``."""
    return [(solver.decode(), float(rest.split(b",")[0]))
            for solver, _, rest in (entry.partition(b":") for entry in record.partition(b"=")[2].split(b";"))]


def _run(script: str, db: Path | None, **extra: str) -> str:
    """``script`` in a fresh process with MIOpen's user db in ``db`` (None: unset) and ``extra``
    in its env; its MIOpen log."""
    env = {**os.environ, "MIOPEN_LOG_LEVEL": "5", "PYTHONPATH": os.pathsep.join(
        filter(None, [str(REPO), os.environ.get("PYTHONPATH")])), **extra}
    for var in (SEED_VAR, TABLES_ENV, "MIOPEN_USER_DB_PATH"):   # the shipped table alone, in the dir named here
        env.pop(var, None)
    if db is not None:
        env["MIOPEN_USER_DB_PATH"] = str(db)
    done = subprocess.run([sys.executable, "-c", script], env=env, cwd=REPO, capture_output=True, text=True,
                          timeout=1200, check=False)
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout + done.stderr


def test_the_installed_miopen_build_has_a_shipped_table():
    version = miopen_db_version()
    assert version is not None, "no MIOpen build string in the loaded libMIOpen"
    assert any((TABLE_DIR / TABLE_SUBDIR).glob(f"*.{version}{TABLE_SUFFIX}")), (
        f"no shipped MIOpen find table for {version}; "
        "`python -m benchmark.kernels.miopen_table kokoro --write` makes one"
    )
    assert version in LOCKED_IN_DB_DIR, f"where MIOpen {version} locks its db is not known"


def _seeding_applies(tmp_path: Path) -> str:
    """This GPU's db name, if a shipped table and the seeding apply in ``tmp_path``; else skip."""
    name = db_name(0)
    if not table_path(TABLE_DIR, name).is_file():
        pytest.skip(f"no shipped MIOpen find table for {name}")
    if not _on_local_fs(tmp_path):
        pytest.skip(f"{tmp_path} is not on a local filesystem, where M* seeds no db (--basetemp names another)")
    return name


def test_a_seeded_conv_runs_on_its_record(tmp_path):
    name = _seeding_applies(tmp_path)
    shipped = _records(gzip.decompress(table_path(TABLE_DIR, name).read_bytes()))
    assert SEEDED in shipped

    # the control, on an empty db: MIOpen's find times the conv and records it under SEEDED
    log = _run(_CONTROL, tmp_path / "control")
    control_db = tmp_path / "control" / f"{name}.ufdb.txt"
    control = _records(control_db.read_bytes())
    assert list(control) == [SEEDED], f"the conv is MIOpen's problem {list(control)}"
    assert _FIND_START.findall(log) == [SEEDED.decode()] and len(_CHOSEN.findall(log)) == 1, (
        "MIOpen's log shows no find of the conv"
    )
    # MIOpen locked its db where LOCKED_IN_DB_DIR says this build does, the lock the seeding takes
    assert lock_path(control_db).is_file(), (
        f"MIOpen {miopen_db_version()} made no lock at {lock_path(control_db)}: it locks its db elsewhere"
    )

    log = _run(_RUN, tmp_path / "seeded")
    after = _records((tmp_path / "seeded" / f"{name}.ufdb.txt").read_bytes())
    # MIOpen's find took the seeded record: it returned a solver at the time the record holds
    chosen = [(solver, float(t)) for solver, t in _CHOSEN.findall(log)]
    assert any(solver == s and math.isclose(t, seeded_t, rel_tol=1e-5)
               for solver, t in chosen for s, seeded_t in _timings(shipped[SEEDED])), (
        f"no conv ran on the seeded record: MIOpen chose {chosen}"
    )
    # and timed only the odd conv, the one problem it recorded
    added = sorted(after.keys() - shipped.keys())
    assert len(added) == 1, f"MIOpen recorded {added}, where only the unseeded conv was new"
    starts = _FIND_START.findall(log)
    assert starts == [added[0].decode()], f"MIOpen's find timed {starts}, where only {added[0]} was new"
    assert after[SEEDED] == shipped[SEEDED]
    assert all(after[key] == record for key, record in shipped.items()), "a seeded record was rewritten"


def test_a_conv_miopen_found_in_its_default_dir_runs_on_that_record_in_m_star_s(tmp_path):
    """An upgrade to M*'s own db dir: what MIOpen recorded in ~/.config/miopen before is taken
    over by the first start there, so a conv no table holds runs on that record, untimed."""
    name = _seeding_applies(tmp_path)
    home, cache = tmp_path / "home", tmp_path / "cache"
    home.mkdir()
    env = {"HOME": str(home), "XDG_CACHE_HOME": str(cache)}

    # before: no MIOPEN_USER_DB_PATH, so MIOpen times the odd conv and records it in its default dir
    log = _run(_ODD_ONLY, None, **env)
    before = _records((home / ".config" / "miopen" / f"{name}.ufdb.txt").read_bytes())
    (odd,) = before
    assert _FIND_START.findall(log) == [odd.decode()], "MIOpen's log shows no find of the odd conv"

    # after: the seeding takes MIOpen's db over into M*'s dir, then adds the table
    log = _run(_RUN, None, **env)
    mine = _records((cache / "mstar" / "miopen" / f"{name}.ufdb.txt").read_bytes())
    assert mine[odd] == before[odd] and SEEDED in mine
    assert _FIND_START.findall(log) == [], f"MIOpen timed {_FIND_START.findall(log)}, where each conv had a record"
    assert "took over the 1 records of" in log
