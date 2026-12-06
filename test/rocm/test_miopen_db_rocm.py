"""MIOpen's shipped find tables (``mstar.kernels.miopen_db``) against the real MIOpen on an AMD
GPU: the installed torch's MIOpen build has one, and a conv problem a table holds runs on its
record, in a fresh process seeded into an empty user db, without MIOpen's find timing it again.
"""
import gzip
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mstar.kernels.miopen_db import LOCKED_IN_DB_DIR, SEED_VAR, TABLE_DIR, TABLE_SUFFIX, db_name, miopen_db_version
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="needs an AMD GPU")

REPO = Path(__file__).resolve().parents[2]
# a problem of Kokoro's in the gfx942 table, of a size MIOpen's own find-db is unlikely to hold:
# conv1d of [1, 514, 48] by [1024, 514, 3], padding 1
SEEDED = b"514-1-48-1x3-1024-1-48-1-0x1-1x1-1x1-0-NCHW-FP32-F"

_RUN = """
import torch
from mstar.kernels.miopen_db import seed_user_db

merged = seed_user_db(0)
assert merged is not None and merged.added == merged.total, merged
# the problem the table holds, then one no table does (odd sizes): MIOpen's find records that one
torch.nn.functional.conv1d(torch.randn(1, 514, 48, device="cuda"), torch.randn(1024, 514, 3, device="cuda"), padding=1)
torch.nn.functional.conv1d(torch.randn(3, 5, 77, device="cuda"), torch.randn(7, 5, 9, device="cuda"))
torch.cuda.synchronize()
"""


def _records(data: bytes) -> dict[bytes, bytes]:
    return {line.partition(b"=")[0]: line for line in data.splitlines() if b"=" in line}


def test_the_installed_miopen_build_has_a_shipped_table():
    version = miopen_db_version()
    assert version is not None, "no MIOpen build string in the loaded libMIOpen"
    assert any(TABLE_DIR.glob(f"*.{version}{TABLE_SUFFIX}")), (
        f"no shipped MIOpen find table for {version}; `python -m benchmark.kernels.miopen_table kokoro` makes one"
    )
    assert version in LOCKED_IN_DB_DIR, f"where MIOpen {version} locks its db is not known"


def test_a_seeded_conv_runs_on_its_record(tmp_path):
    name = db_name(0)
    table = TABLE_DIR / f"{name}{TABLE_SUFFIX}"
    if not table.is_file():
        pytest.skip(f"no shipped MIOpen find table for {name}")
    shipped = _records(gzip.decompress(table.read_bytes()))
    assert SEEDED in shipped

    env = {**os.environ, "MIOPEN_USER_DB_PATH": str(tmp_path), "PYTHONPATH": os.pathsep.join(
        filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}
    env.pop(SEED_VAR, None)
    subprocess.run([sys.executable, "-c", _RUN], env=env, cwd=REPO, check=True, timeout=1200)

    after = _records((tmp_path / f"{name}.ufdb.txt").read_bytes())
    assert after[SEEDED] == shipped[SEEDED], "MIOpen's find timed a problem the table holds"
    assert all(after[key] == record for key, record in shipped.items()), "a seeded record was rewritten"
    added = sorted(after.keys() - shipped.keys())
    assert len(added) == 1, f"MIOpen recorded {added}, where only the unseeded conv was new"
