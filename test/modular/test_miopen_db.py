"""MIOpen's shipped tuning tables (``mstar.kernels.miopen_db``): how a device and a MIOpen build
name their databases, seeding MIOpen's user databases without replacing what they hold, and
the starts that get no table. CPU only: the device and the loaded MIOpen are faked."""
import logging
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from mstar.kernels import miopen_db  # noqa: E402
from mstar.kernels.miopen_db import TABLE_DIR, db_basename, merge_missing, miopen_db_version, seed_user_db  # noqa: E402

VERSION = "HIP.3_5_1_dabb6df2b9"


@pytest.mark.parametrize("arch, cus, name", [
    # names of the databases MIOpen ships in share/miopen/db
    ("gfx942", 304, "gfx942130"),   # MI300X, MI325X
    ("gfx942", 228, "gfx942e4"),    # MI300A
    ("gfx90a", 110, "gfx90a6e"),    # MI250X (one GCD)
    ("gfx1030", 36, "gfx1030_36"),
    ("gfx803", 64, "gfx803_64"),
    ("gfx942", 38, "gfx942_38"),    # an MI300X in CPX mode
])
def test_a_device_is_named_by_its_arch_and_cus(arch, cus, name):
    assert db_basename(arch, cus) == name


def test_the_user_db_is_where_miopen_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MIOPEN_USER_DB_PATH", raising=False)
    assert miopen_db.user_db_dir() == tmp_path / "home" / ".config" / "miopen"
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", "")
    assert miopen_db.user_db_dir() == tmp_path / "home" / ".config" / "miopen"
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path / "db"))
    assert miopen_db.user_db_dir() == tmp_path / "db"


def test_the_build_string_is_read_from_the_library(tmp_path):
    lib = tmp_path / "libMIOpen.so"
    lib.write_bytes(b"\x7fELF" + b"\0" * 4096 + b"~/.config/miopen/\0HIP.3_5_1_dabb6df2b9\0gfx942\0" + b"\1" * 4096)
    assert miopen_db_version(lib) == VERSION
    other = tmp_path / "libother.so"
    other.write_bytes(b"\x7fELF" + b"\0HIP.three\0" + b"\0" * 64)
    assert miopen_db_version(other) is None
    assert miopen_db_version(tmp_path / "missing.so") is None


def _db(path, *lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(lines))
    return path


def test_merge_adds_only_the_problems_the_user_db_lacks(tmp_path):
    table = _db(tmp_path / "t.txt", b"p1=ConvA:1,2\n", b"p2=ConvB:3\n", b"p3=ConvC:4\n")
    user = _db(tmp_path / "u.txt", b"p2=ConvMine:9\n")
    assert merge_missing(table, user) == (2, 3)
    assert user.read_bytes() == b"p2=ConvMine:9\np1=ConvA:1,2\np3=ConvC:4\n"
    assert merge_missing(table, user) == (0, 3)
    assert user.read_bytes() == b"p2=ConvMine:9\np1=ConvA:1,2\np3=ConvC:4\n"


def test_merge_creates_the_user_db_and_ends_a_cut_line(tmp_path):
    table = _db(tmp_path / "t.txt", b"p1=a\n", b"p2=b")
    fresh = tmp_path / "new" / "dir" / "u.txt"
    assert merge_missing(table, fresh) == (2, 2)
    assert fresh.read_bytes() == b"p1=a\np2=b\n"
    cut = _db(tmp_path / "cut.txt", b"p1=mine")
    assert merge_missing(table, cut) == (1, 2)
    assert cut.read_bytes() == b"p1=mine\np2=b\n"


@pytest.fixture
def mi300x(tmp_path, monkeypatch):
    """A gfx942 with 304 CUs under MIOpen ``VERSION``, a table dir and a user db dir under tmp_path."""
    props = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-", multi_processor_count=304)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: VERSION)
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path / "user"))
    tables = tmp_path / "tables"
    _db(tables / f"gfx942130.{VERSION}.ufdb.txt", b"p1=ConvA:0.1,0,ConvA\n", b"p2=ConvB:0.2,0,ConvB\n")
    _db(tables / f"gfx942130.{VERSION}.udb.txt", b"p1=ConvA:1,2,3\n", b"p2=ConvB:4,5\n")
    return SimpleNamespace(props=props, tables=tables, user=tmp_path / "user")


def test_seeding_fills_the_files_miopen_reads(mi300x, caplog):
    _db(mi300x.user / f"gfx942130.{VERSION}.udb.txt", b"p1=ConvA:9,9,9\n")
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) == {"ufdb": 2, "udb": 1}
    assert (mi300x.user / f"gfx942130.{VERSION}.ufdb.txt").read_bytes() == (
        mi300x.tables / f"gfx942130.{VERSION}.ufdb.txt").read_bytes()
    assert (mi300x.user / f"gfx942130.{VERSION}.udb.txt").read_bytes() == b"p1=ConvA:9,9,9\np2=ConvB:4,5\n"
    (line,) = [r.getMessage() for r in caplog.records]
    assert "added 2 of 2 ufdb records and 1 of 2 udb records" in line and f"gfx942130.{VERSION}" in line
    assert seed_user_db(0, mi300x.tables) == {"ufdb": 0, "udb": 0}


@pytest.mark.parametrize("change, wanted", [
    (lambda mp, props: mp.setattr(miopen_db, "miopen_db_version", lambda: "HIP.3_5_2_cd957402"),
     "gfx942130.HIP.3_5_2_cd957402"),                                            # another MIOpen build
    (lambda mp, props: setattr(props, "multi_processor_count", 80), f"gfx94250.{VERSION}"),   # MI308X
    (lambda mp, props: (setattr(props, "gcnArchName", "gfx950:sramecc+:xnack-"),
                        setattr(props, "multi_processor_count", 256)), f"gfx950100.{VERSION}"),   # MI355X
])
def test_a_start_without_a_table_changes_nothing(mi300x, monkeypatch, caplog, change, wanted):
    change(monkeypatch, mi300x.props)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert not mi300x.user.exists()
    (line,) = [r.getMessage() for r in caplog.records]
    assert f"no shipped tuning table for {wanted} (shipped: gfx942130.{VERSION})" in line


def test_an_unreadable_build_or_unwritable_db_is_logged_not_raised(mi300x, monkeypatch, caplog):
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: None)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: VERSION)
    mi300x.user.write_text("a file where the dir should be")
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert [r.levelname for r in caplog.records] == ["INFO", "WARNING"]


_NAME = re.compile(r"gfx[0-9a-f]+(?:_\d+)?\.(?:HIP|OpenCL)\.\d+_\d+_\d+_[0-9A-Za-z]*\.(ufdb|udb)\.txt")


def test_shipped_tables_are_well_formed():
    files = sorted(TABLE_DIR.glob("*"))
    assert files, "no MIOpen table shipped"
    names = {}
    for path in files:
        m = _NAME.fullmatch(path.name)
        assert m, f"{path.name}: not a MIOpen user-db name"
        names.setdefault(path.name.rsplit(".", 2)[0], set()).add(m.group(1))
        lines = path.read_bytes().splitlines(keepends=True)
        assert lines and all(line.endswith(b"\n") and b"=" in line for line in lines), path.name
        keys = [line.partition(b"=")[0] for line in lines]
        assert len(keys) == len(set(keys)), f"{path.name}: a problem twice"
    assert all(kinds == {"ufdb", "udb"} for kinds in names.values()), names
