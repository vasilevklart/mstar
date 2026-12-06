"""MIOpen's shipped tuning tables (``mstar.kernels.miopen_db``): how a device and a MIOpen build
name their databases and where MIOpen keeps them, seeding MIOpen's user databases without
replacing what they hold, and the starts that get no table. CPU only: the device and the loaded
MIOpen are faked."""
import errno
import gzip
import logging
import os
import re
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from mstar.kernels import miopen_db  # noqa: E402
from mstar.kernels.miopen_db import (  # noqa: E402
    LOCKED_IN_DB_DIR,
    SEED_VAR,
    TABLE_DIR,
    db_basename,
    merge_missing,
    miopen_db_version,
    seed_user_db,
)

VERSION = "HIP.3_5_1_dabb6df2b9"


@pytest.mark.parametrize("arch, cus, name", [
    # names of the databases MIOpen ships in share/miopen/db
    ("gfx942:sramecc+:xnack-", 304, "gfx942130"),   # MI300X, MI325X
    ("gfx942", 228, "gfx942e4"),    # MI300A
    ("gfx90a", 110, "gfx90a6e"),    # MI250X (one GCD)
    ("gfx1030", 36, "gfx1030_36"),
    ("gfx803", 64, "gfx803_64"),
    ("gfx942", 38, "gfx942_38"),    # an MI300X in CPX mode
    ("gfx942:sramecc+:xnack+", 304, "gfx942_xnack130"),   # HSA_XNACK=1
])
def test_a_device_is_named_by_its_arch_and_cus(arch, cus, name):
    assert db_basename(arch, cus) == name


def _unset(monkeypatch, var):
    """Unset ``var`` for the test; set then deleted, so teardown also removes what the code sets."""
    monkeypatch.setenv(var, "")
    monkeypatch.delenv(var)


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """HOME, XDG_CACHE_HOME and TMPDIR under tmp_path on a local filesystem, seeding on and
    MIOPEN_USER_DB_PATH unset."""
    monkeypatch.setattr(miopen_db, "_on_network_fs", lambda path: False)  # tmp_path may be on NFS
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.delenv(SEED_VAR, raising=False)
    _unset(monkeypatch, "MIOPEN_USER_DB_PATH")
    return SimpleNamespace(owned=tmp_path / "cache" / "mstar" / "miopen", miopen_default=tmp_path / "home" / ".config")


def test_m_star_owns_the_user_db_unless_one_is_named(homes, tmp_path, monkeypatch):
    assert miopen_db.owned_user_db_dir() == homes.owned and homes.owned.is_dir()
    # the user's own: merge_missing opens the db file itself to every user, as MIOpen's shared dbs are
    assert stat.S_IMODE(homes.owned.stat().st_mode) == 0o700
    (default,) = miopen_db.user_db_env().values()
    assert default(None) == default("") == str(homes.owned)
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", "~/db")
    assert miopen_db.user_db_env() == {}
    assert miopen_db.user_db_dir() == tmp_path / "home" / "db"
    # no usable HOME: MIOpen's ~ is the temp directory
    monkeypatch.setenv("HOME", "/")
    assert miopen_db.user_db_dir() == tmp_path / "tmp" / "db"
    # a cache on a network filesystem: the user's own dir in the temp directory, as MIOpen keeps
    # its db off one
    monkeypatch.setattr(miopen_db, "_on_network_fs", lambda path: True)
    assert miopen_db.owned_user_db_dir() == tmp_path / "tmp" / f"mstar-miopen-{os.getuid()}"
    assert not homes.miopen_default.exists()


def test_m_star_s_db_dir_is_this_user_s_alone(homes, tmp_path, monkeypatch, caplog):
    """MIOpen opens the db files it writes to every user, so the directory is what keeps them
    this user's: one with a wider mode is narrowed, and a symlink or another user's refused."""
    homes.owned.mkdir(parents=True)
    homes.owned.chmod(0o755)
    assert miopen_db.owned_user_db_dir() == homes.owned
    assert stat.S_IMODE(homes.owned.stat().st_mode) == 0o700
    uid = os.getuid()
    with monkeypatch.context() as other_user, caplog.at_level(logging.WARNING, logger=miopen_db.__name__):
        other_user.setattr(os, "getuid", lambda: uid + 1)
        assert miopen_db.owned_user_db_dir() is None
        assert miopen_db.user_db_env() == {}
    assert f"user {uid} owns it" in caplog.text
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    homes.owned.rmdir()
    homes.owned.symlink_to(elsewhere)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=miopen_db.__name__):
        assert miopen_db.owned_user_db_dir() is None
        assert miopen_db.user_db_env() == {}
    # said once, though every process start asks twice or more
    (record,) = caplog.records
    assert "it is a symlink; MIOPEN_USER_DB_PATH names another" in record.getMessage()


def test_no_seeding_into_another_user_s_dir(mi300x, homes, monkeypatch, caplog):
    homes.owned.mkdir(parents=True, mode=0o700)
    uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: uid + 1)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert "MIOPEN_USER_DB_PATH" not in os.environ
    assert not any(homes.owned.iterdir())
    assert [r.levelname for r in caplog.records] == ["WARNING", "WARNING"]   # whose dir, and so no seeding


@pytest.mark.parametrize("off", ["0", "off", "False"])
def test_with_seeding_off_m_star_owns_no_user_db(homes, monkeypatch, off):
    monkeypatch.setenv(SEED_VAR, off)
    assert miopen_db.owned_user_db_dir() is None
    assert miopen_db.user_db_env() == {}
    assert not homes.owned.exists()


def test_a_rocm_process_gets_m_star_s_user_db(homes, monkeypatch):
    """The conductor and each worker set it before their first device call (``Platform.process_env_defaults``)."""
    from mstar import platforms

    monkeypatch.setattr(torch.version, "hip", "7.2")
    platforms.apply_process_env_defaults()
    assert os.environ["MIOPEN_USER_DB_PATH"] == str(homes.owned)
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", "/theirs")
    platforms.apply_process_env_defaults()
    assert os.environ["MIOPEN_USER_DB_PATH"] == "/theirs"


def test_a_local_dir_is_not_a_network_filesystem():
    # statfs of the nearest existing parent, as MIOpen checks a db dir it hasn't made yet: procfs
    # here, read right (PROC_SUPER_MAGIC), so a misread struct can't pass as "not networked"
    assert miopen_db._fs_type(Path("/proc/not/made/yet")) == 0x9FA0
    assert miopen_db._on_network_fs(Path("/proc/not/made/yet")) is False


def test_the_build_string_is_read_from_the_library(tmp_path):
    lib = tmp_path / "libMIOpen.so"
    lib.write_bytes(b"\x7fELF" + b"\0" * 4096 + b"~/.config/miopen/\0HIP.3_5_1_dabb6df2b9\0gfx942\0" + b"\1" * 4096)
    assert miopen_db_version(lib) == VERSION
    # scanned once per file in a process (a start asks twice), and again once the file changes
    hits = miopen_db._read_version.cache_info().hits
    assert miopen_db_version(lib) == VERSION
    assert miopen_db._read_version.cache_info().hits == hits + 1
    lib.write_bytes(b"\x7fELF" + b"\0HIP.3_5_2_cd957402\0" + b"\1" * 64)
    assert miopen_db_version(lib) == "HIP.3_5_2_cd957402"
    other = tmp_path / "libother.so"
    other.write_bytes(b"\x7fELF" + b"\0HIP.three\0" + b"\0" * 64)
    assert miopen_db_version(other) is None
    assert miopen_db_version(tmp_path / "missing.so") is None


def _db(path, *lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(lines))
    return path


def _table(path, *lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(b"".join(lines)))
    return path


def test_merge_adds_only_the_problems_the_user_db_lacks(tmp_path):
    table = _table(tmp_path / "t.txt.gz", b"p1=ConvA:1,2\n", b"p2=ConvB:3\n", b"p3=ConvC:4\n")
    user = _db(tmp_path / "u.txt", b"p2=ConvMine:9\n")
    assert merge_missing(table, user) == (2, 3)
    assert user.read_bytes() == b"p2=ConvMine:9\np1=ConvA:1,2\np3=ConvC:4\n"
    stamp = (tmp_path / "u.txt.time").read_text()
    assert 0 < int(stamp) <= time.monotonic_ns()  # MIOpen's cue to read the db again, on its clock
    assert merge_missing(table, user) == (0, 3)
    assert user.read_bytes() == b"p2=ConvMine:9\np1=ConvA:1,2\np3=ConvC:4\n"
    assert (tmp_path / "u.txt.time").read_text() == stamp


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_merge_creates_the_user_db_and_ends_a_cut_line(tmp_path):
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n", b"p2=b")
    fresh = tmp_path / "new" / "dir" / "u.txt"
    assert merge_missing(table, fresh) == (2, 2)
    assert fresh.read_bytes() == b"p1=a\np2=b\n"
    lock = miopen_db.lock_path(fresh)
    assert lock == fresh.parent / "miopen-lockfiles" / "u.txt.lock" and lock.is_file()
    # as MIOpen makes a db, its lock file and their directory: open to every user's MIOpen
    assert [_mode(fresh), _mode(lock), _mode(lock.parent)] == [0o666, 0o777, 0o777]
    assert sorted(p.name for p in fresh.parent.iterdir()) == ["miopen-lockfiles", "u.txt", "u.txt.time"]
    cut = _db(tmp_path / "cut.txt", b"p1=mine")
    assert merge_missing(table, cut) == (1, 2)
    assert cut.read_bytes() == b"p1=mine\np2=b\n"


def test_merge_keeps_the_modes_of_what_exists(tmp_path):
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    user = _db(tmp_path / "user" / "u.txt", b"p0=mine\n")
    lock = miopen_db.lock_path(user)
    lock.parent.mkdir()
    lock.write_bytes(b"")
    stamp = _db(tmp_path / "user" / "u.txt.time", b"1")
    modes = {user: 0o640, lock: 0o640, lock.parent: 0o750, stamp: 0o600}
    for path, mode in modes.items():
        path.chmod(mode)
    assert merge_missing(table, user) == (1, 1)
    assert user.read_bytes() == b"p0=mine\np1=a\n" and int(stamp.read_text()) > 1
    assert {path: _mode(path) for path in modes} == modes


@pytest.mark.parametrize("link", ["db", "lock", "lock dir"])
def test_merge_goes_through_no_symlink(tmp_path, link):
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    theirs = _db(tmp_path / "theirs" / "f", b"theirs\n")
    theirs.chmod(0o644)
    user = tmp_path / "user" / "u.txt"
    user.parent.mkdir()
    lock = miopen_db.lock_path(user)
    if link == "db":
        user.symlink_to(theirs)
    elif link == "lock":
        lock.parent.mkdir()
        lock.symlink_to(theirs)
    else:
        lock.parent.symlink_to(theirs.parent)
    with pytest.raises(OSError):
        merge_missing(table, user)
    assert theirs.read_bytes() == b"theirs\n" and _mode(theirs) == 0o644
    assert sorted(p.name for p in theirs.parent.iterdir()) == ["f"]


def test_the_stamp_replaces_a_symlink_not_its_target(tmp_path):
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    theirs = _db(tmp_path / "theirs", b"theirs\n")
    user = tmp_path / "user" / "u.txt"
    stamp = user.with_name("u.txt.time")
    user.parent.mkdir()
    stamp.symlink_to(theirs)
    assert merge_missing(table, user) == (1, 1)
    assert theirs.read_bytes() == b"theirs\n"
    assert not stamp.is_symlink() and int(stamp.read_text()) > 0


def test_a_write_cut_short_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = _db(tmp_path / "u.txt", b"p0=mine\n")

    def full_disk(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", full_disk)
    with pytest.raises(OSError, match="No space"):
        miopen_db._publish(path, b"p0=mine\np1=a\n", 0o644)
    assert path.read_bytes() == b"p0=mine\n"
    assert sorted(tmp_path.iterdir()) == [path]   # no temp file left


@pytest.mark.parametrize("fails", ["stamp", "db"])
def test_a_merge_cut_short_adds_nothing_and_the_next_one_adds_all(tmp_path, monkeypatch, fails):
    """The stamp goes first: a db with the table's records always has a stamp newer than any
    MIOpen read of the db before them."""
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n", b"p2=b\n")
    user = _db(tmp_path / "user" / "u.txt", b"p0=mine\n")
    publish = miopen_db._publish

    def full_disk(path, data, mode):
        if path.name.endswith(".time") == (fails == "stamp"):
            raise OSError(errno.ENOSPC, "No space left on device")
        publish(path, data, mode)

    monkeypatch.setattr(miopen_db, "_publish", full_disk)
    with pytest.raises(OSError, match="No space"):
        merge_missing(table, user)
    assert user.read_bytes() == b"p0=mine\n"
    monkeypatch.setattr(miopen_db, "_publish", publish)
    t0 = time.monotonic_ns()
    assert merge_missing(table, user) == (2, 2)
    assert user.read_bytes() == b"p0=mine\np1=a\np2=b\n"
    assert int(user.with_name("u.txt.time").read_text()) >= t0


# a MIOpen in another process: takes the db's lock as MIOpen's LockFile does (a POSIX record
# lock on miopen-lockfiles/<db>.lock), says so, then writes its record and lets go
_MIOPEN_WRITER = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)
fcntl.lockf(fd, fcntl.LOCK_EX)
print("locked", flush=True)
time.sleep(float(sys.argv[3]))
with open(sys.argv[2], "wb") as f:
    f.write(b"p1=mine\\n")
os.close(fd)
"""


def _writer(user, hold_s):
    lock = miopen_db.lock_path(user)
    lock.parent.mkdir(parents=True, exist_ok=True)
    writer = subprocess.Popen([sys.executable, "-c", _MIOPEN_WRITER, str(lock), str(user), str(hold_s)],
                              stdout=subprocess.PIPE)
    assert writer.stdout.readline() == b"locked\n"
    return writer


def test_merge_waits_for_a_miopen_writing_the_db(tmp_path):
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n", b"p2=b\n")
    user = tmp_path / "user" / "u.txt"
    writer = _writer(user, 0.5)
    try:
        # read after the writer let go: p1 is its record, so only p2 is added
        assert merge_missing(table, user) == (1, 2)
    finally:
        writer.wait(timeout=30)
    assert user.read_bytes() == b"p1=mine\np2=b\n"


def test_a_lock_held_too_long_times_out(tmp_path):
    user = tmp_path / "user" / "u.txt"
    writer = _writer(user, 5)
    try:
        with pytest.raises(TimeoutError), miopen_db.miopen_lock(user, timeout=0.3):
            pass
    finally:
        writer.kill()
        writer.wait(timeout=30)


@pytest.fixture
def mi300x(tmp_path, monkeypatch):
    """A gfx942 with 304 CUs under MIOpen ``VERSION``, a table dir and a user db dir under tmp_path."""
    props = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-", multi_processor_count=304)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: VERSION)
    for var in ("MIOPEN_DEVICE_ARCH", "MIOPEN_DEVICE_CU", SEED_VAR):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(tmp_path / "user"))
    tables = tmp_path / "tables"
    _table(tables / f"gfx942130.{VERSION}.ufdb.txt.gz", b"p1=ConvA:0.1,0,ConvA\n", b"p2=ConvB:0.2,0,ConvB\n")
    return SimpleNamespace(props=props, tables=tables, user=tmp_path / "user")


def test_seeding_fills_the_file_miopen_reads(mi300x, caplog):
    user_db = _db(mi300x.user / f"gfx942130.{VERSION}.ufdb.txt", b"p1=ConvMine:0.3,0,ConvMine\n")
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) == (1, 2)
    assert user_db.read_bytes() == b"p1=ConvMine:0.3,0,ConvMine\np2=ConvB:0.2,0,ConvB\n"
    assert sorted(p.name for p in mi300x.user.glob("*.txt")) == [user_db.name]
    (line,) = [r.getMessage() for r in caplog.records]
    assert f"added 1 of the 2 records of the shipped gfx942130.{VERSION} table" in line
    assert seed_user_db(0, mi300x.tables) == (0, 2)


def test_seeding_with_no_db_named_fills_m_star_s_own(mi300x, homes, monkeypatch):
    """An engine built outside a worker, which set no ``MIOPEN_USER_DB_PATH``: the seeding sets it
    for this process's MIOpen, which reads it at its first db access, and fills the db there."""
    assert seed_user_db(0, mi300x.tables) == (2, 2)
    assert os.environ["MIOPEN_USER_DB_PATH"] == str(homes.owned)
    seeded = (homes.owned / f"gfx942130.{VERSION}.ufdb.txt").read_bytes()
    assert seeded == b"p1=ConvA:0.1,0,ConvA\np2=ConvB:0.2,0,ConvB\n"
    assert not homes.miopen_default.exists()
    assert not mi300x.user.exists()


def test_seeding_off_adds_nothing(mi300x, monkeypatch, caplog):
    monkeypatch.setenv(SEED_VAR, "0")
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert not mi300x.user.exists()
    assert f"{SEED_VAR}=0" in caplog.text


def test_a_build_whose_db_lock_is_not_known_is_not_seeded(mi300x, monkeypatch, caplog):
    """Another 3.5.1 build (ROCm 7.1's is one) can lock its db under the temp dir: a merge under
    the wrong lock could lose a record MIOpen writes meanwhile."""
    other = "HIP.3_5_1_0123456789"
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: other)
    _table(mi300x.tables / f"gfx942130.{other}.ufdb.txt.gz", b"p1=ConvA:0.1,0,ConvA\n")
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert not mi300x.user.exists()
    (record,) = caplog.records
    assert record.levelname == "WARNING" and f"where MIOpen {other} locks its db is not known" in record.getMessage()


@pytest.mark.parametrize("change, wanted", [
    (lambda mp, props: mp.setattr(miopen_db, "miopen_db_version", lambda: "HIP.3_5_2_cd957402"),
     "gfx942130.HIP.3_5_2_cd957402"),                                            # another MIOpen build
    (lambda mp, props: setattr(props, "multi_processor_count", 80), f"gfx94250.{VERSION}"),   # MI308X
    (lambda mp, props: (setattr(props, "gcnArchName", "gfx950:sramecc+:xnack-"),
                        setattr(props, "multi_processor_count", 256)), f"gfx950100.{VERSION}"),   # MI355X
    (lambda mp, props: setattr(props, "gcnArchName", "gfx942:sramecc+:xnack+"), f"gfx942_xnack130.{VERSION}"),
    (lambda mp, props: mp.setenv("MIOPEN_DEVICE_CU", "80"), f"gfx94250.{VERSION}"),   # MIOpen's overrides
    (lambda mp, props: mp.setenv("MIOPEN_DEVICE_ARCH", "gfx90a"), f"gfx90a130.{VERSION}"),
])
def test_a_start_without_a_table_changes_nothing(mi300x, monkeypatch, caplog, change, wanted):
    """And says so; a first start's warning comes once its nodes are built (``warn_untabled``)."""
    change(monkeypatch, mi300x.props)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert not mi300x.user.exists()
    (record,) = caplog.records
    assert f"no shipped find table for {wanted} (shipped: gfx942130.{VERSION})" in record.getMessage()
    assert record.levelname == "INFO"
    assert miopen_db.untabled_first_start(0, mi300x.tables) == wanted


def test_only_a_first_start_without_a_table_is_warned_about(mi300x, monkeypatch, caplog):
    """MIOpen's find records the first start's conv problems in its user db, which later starts read."""
    assert miopen_db.untabled_first_start(0, mi300x.tables) is None   # a table matches
    other = "HIP.3_5_2_cd957402"
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: other)
    assert miopen_db.untabled_first_start(0, mi300x.tables) == f"gfx942130.{other}"
    monkeypatch.setenv(SEED_VAR, "0")
    assert miopen_db.untabled_first_start(0, mi300x.tables) is None
    monkeypatch.delenv(SEED_VAR)
    _db(mi300x.user / f"gfx942130.{other}.ufdb.txt", b"p1=ConvMine:0.3,0,ConvMine\n")
    assert miopen_db.untabled_first_start(0, mi300x.tables) is None
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: None)
    monkeypatch.setattr(miopen_db, "loaded_miopen", lambda: Path("/opt/libMIOpen.so"))
    assert miopen_db.untabled_first_start(0, mi300x.tables) == "the MIOpen in /opt/libMIOpen.so"
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        miopen_db.warn_untabled(f"gfx942130.{other}")
    (record,) = caplog.records
    assert record.levelname == "WARNING" and f"no shipped find table for gfx942130.{other}" in record.getMessage()


def test_a_db_on_a_network_filesystem_is_not_seeded(mi300x, monkeypatch, caplog):
    """A POSIX lock there may not keep out MIOpen on other hosts, which also lock with a hard link."""
    monkeypatch.setattr(miopen_db, "_on_network_fs", lambda path: path == mi300x.user)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert not mi300x.user.exists()
    (record,) = caplog.records
    assert record.levelname == "INFO" and "network filesystem" in record.getMessage()


def test_an_unreadable_build_table_or_db_is_logged_not_raised(mi300x, monkeypatch, caplog):
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: None)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: VERSION)
    mi300x.user.write_text("a file where the dir should be")
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    mi300x.user.unlink()
    table = mi300x.tables / f"gfx942130.{VERSION}.ufdb.txt.gz"
    table.write_bytes(table.read_bytes()[:-12])   # a cut download: gzip's EOFError
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert [r.levelname for r in caplog.records] == ["INFO", "WARNING", "WARNING"]


_NAME = re.compile(
    r"gfx[0-9a-f]+(?:_xnack)?(?:[0-9a-f]+|_\d+)\.(?:HIP|OpenCL)\.\d+_\d+_\d+_[0-9A-Za-z]*\.ufdb\.txt\.gz"
)


def test_shipped_tables_are_well_formed():
    files = sorted(TABLE_DIR.glob("*"))
    assert files, "no MIOpen table shipped"
    for path in files:
        assert _NAME.fullmatch(path.name), f"{path.name}: not a gzipped MIOpen find-db name"
        lines = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
        assert lines and all(line.endswith(b"\n") and b"=" in line for line in lines), path.name
        keys = [line.partition(b"=")[0] for line in lines]
        assert len(keys) == len(set(keys)), f"{path.name}: a problem twice"
        # a table seeds only on a build whose db lock is known
        version = path.name.removesuffix(miopen_db.TABLE_SUFFIX).partition(".")[2]
        assert version in LOCKED_IN_DB_DIR, f"{path.name}: where MIOpen {version} locks its db is not known"


def test_the_table_script_writes_sorted_records_without_a_timestamp():
    from benchmark.kernels.miopen_table import read_records, table_bytes

    records = read_records(b"p2=b\np1=a\n\np3=c\np1=a2")
    assert records == {b"p2": b"p2=b\n", b"p1": b"p1=a2\n", b"p3": b"p3=c\n"}
    data = table_bytes(records)
    assert gzip.decompress(data) == b"p1=a2\np2=b\np3=c\n"
    assert data[4:8] == bytes(4)   # gzip's header MTIME
    assert table_bytes(dict(reversed(records.items()))) == data


def test_the_table_script_refuses_a_taken_port(tmp_path, monkeypatch):
    """Something else answering /health there would end the cold start before its convs ran."""
    from benchmark.kernels import miopen_table

    monkeypatch.setattr(miopen_table.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("started a server"))
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(SystemExit, match=f"port {port} is taken"):
            miopen_table.cold_start("kokoro", tmp_path / "db", port, 1, [])


@pytest.mark.parametrize("held", ["gfx942130.HIP.3_5_1_dabb6df2b9.udb.txt", "miopen-lockfiles"])
def test_the_table_script_starts_only_on_an_empty_db(tmp_path, monkeypatch, held):
    """A tuned perf-db (``*.udb.txt``) would change the timings the table records, and a find-db
    would skip its problems."""
    from benchmark.kernels import miopen_table

    (tmp_path / "db").mkdir()
    (tmp_path / "db" / held).touch()
    monkeypatch.setattr(miopen_table, "cold_start", lambda *args: pytest.fail("started a server"))
    monkeypatch.setattr(sys, "argv", ["miopen_table", "kokoro", "--db", str(tmp_path / "db"), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="is not empty"):
        miopen_table.main()


class _Node(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.layer = torch.nn.Conv1d(1, 1, 3) if conv else torch.nn.Linear(2, 2)

    def to(self, *args, **kwargs):   # a "cuda" device on a host without one
        return self


@pytest.mark.parametrize("rocm, device, conv, untabled, seen", [
    (True, "cuda", True, "gfx942130.X", ["untabled?", "seed", "build", "warn gfx942130.X"]),
    (True, "cuda", False, "gfx942130.X", ["untabled?", "seed", "build"]),
    (True, "cuda", True, None, ["untabled?", "seed", "build"]),
    (False, "cuda", True, "gfx942130.X", ["build"]),
    (True, "cpu", True, "gfx942130.X", ["build"]),
])
def test_a_rocm_worker_seeds_before_it_builds_a_node(monkeypatch, rocm, device, conv, untabled, seen):
    """A node's constructor may run convs (LTX's vae_compile), and MIOpen reads
    ``MIOPEN_USER_DB_PATH`` at its first: the seeding comes before any node is built, and the
    first-start warning after, once the nodes show whether one holds a conv layer."""
    from mstar.distributed.communication import WorkerParallelGroups
    from mstar.testing_utils.model import StubModel
    from mstar.worker import engine_manager

    events = []

    class _StopError(Exception):
        """Raised by the build's next step, so nothing after it runs."""

    class _Model(StubModel):
        def get_submodule(self, node_name, device, **kwargs):
            events.append("build")
            return _Node(conv)

    def stop(*args):
        raise _StopError

    monkeypatch.setattr(engine_manager, "current_platform", SimpleNamespace(is_rocm=lambda: rocm))
    monkeypatch.setattr(engine_manager, "untabled_first_start", lambda dev: events.append("untabled?") or untabled)
    monkeypatch.setattr(engine_manager, "seed_user_db", lambda dev: events.append("seed"))
    monkeypatch.setattr(engine_manager, "warn_untabled", lambda name: events.append(f"warn {name}"))
    monkeypatch.setattr(engine_manager, "_refuse_split_combined_walks", stop)
    with pytest.raises(_StopError):
        engine_manager.EngineManager.build(
            node_names={"n"}, device=torch.device(device),
            model_config={"node_groups": [{"node_names": ["n"], "ranks": [0]}]},
            parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
            transfer_engine_info=None, model=_Model(), graph_runtime=SimpleNamespace(),
        )
    assert events == seen
