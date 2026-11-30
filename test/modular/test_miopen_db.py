"""MIOpen's shipped tuning tables (``mstar.kernels.miopen_db``): how a device and a MIOpen build
name their databases and where MIOpen keeps them, seeding MIOpen's user databases without
replacing what they hold, and the starts that get no table. CPU only: the device and the loaded
MIOpen are faked."""
import contextlib
import errno
import gzip
import logging
import os
import re
import socket
import stat
import struct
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
    """HOME, XDG_CACHE_HOME and TMPDIR under tmp_path on a local filesystem, seeding on,
    MIOPEN_USER_DB_PATH unset, and a MIOpen build M* seeds loaded."""
    monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: True)  # tmp_path may be on NFS
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: VERSION)
    # the dirs above M*'s are checked up to tmp_path (the host's above it vary), and no group
    # counts as this user's private one (the host's groups vary too)
    above = miopen_db._unsafe_above
    monkeypatch.setattr(miopen_db, "_unsafe_above", lambda path: above(path, top=tmp_path))
    monkeypatch.setattr(miopen_db, "_private_group", lambda gid: False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    for made in ("cache", "tmp"):
        (tmp_path / made).mkdir()
        (tmp_path / made).chmod(0o755)   # whatever the umask: only this user can write them
    monkeypatch.delenv(SEED_VAR, raising=False)
    _unset(monkeypatch, "MIOPEN_USER_DB_PATH")
    return SimpleNamespace(owned=tmp_path / "cache" / "mstar" / "miopen", miopen_default=tmp_path / "home" / ".config",
                           temp=tmp_path / "tmp" / f"mstar-miopen-{os.getuid()}")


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
    # a cache off a local filesystem: the user's own dir in the temp directory, as MIOpen keeps
    # its db off NFS
    monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: False)
    assert miopen_db.owned_user_db_dir() == tmp_path / "tmp" / f"mstar-miopen-{os.getuid()}"
    assert not homes.miopen_default.exists()


@pytest.mark.parametrize("mode", [0o775, 0o757])
def test_a_db_dir_whose_parent_others_can_write_goes_to_the_temp_dir(homes, caplog, mode):
    """Another user who can write $XDG_CACHE_HOME/mstar can swap M*'s dir there for their own
    once it is checked."""
    mstar = homes.owned.parent
    mstar.mkdir()
    mstar.chmod(mode)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert miopen_db.owned_user_db_dir() == homes.temp
    assert not homes.owned.exists()
    (record,) = caplog.records
    assert record.levelname == "INFO"
    assert f"goes in {homes.temp}, not {homes.owned} ({mstar} is writable by other users)" in record.getMessage()


def _owned_by_another(monkeypatch, path):
    """``os.lstat`` of ``path`` shows another user as its owner."""
    lstat = os.lstat

    def theirs(p, *args, **kwargs):
        st = lstat(p, *args, **kwargs)
        if Path(p) != path:
            return st
        fields = list(st[:10])
        fields[4] = os.getuid() + 1   # st_uid
        return os.stat_result(fields)

    monkeypatch.setattr(os, "lstat", theirs)


def test_m_star_s_cache_dir_may_be_this_user_s_symlink_to_a_safe_dir(homes, tmp_path, monkeypatch, caplog):
    """``~/.cache/mstar -> /data/...`` puts the caches on a bigger disk: M*'s db dir goes where it
    points, named by its real path, if that dir, those above it, and those above the link pass
    the checks. Another user's symlink there could be swapped, so it is not followed."""
    real = tmp_path / "data" / "mstar"
    real.mkdir(parents=True)
    for d in (real, real.parent):
        d.chmod(0o755)
    link = homes.owned.parent
    link.symlink_to(real)
    assert miopen_db.owned_user_db_dir() == real / "miopen"
    assert stat.S_IMODE((real / "miopen").stat().st_mode) == 0o700
    unsafe = {real: f"{real} is writable", real.parent: f"{real.parent} is writable",
              tmp_path / "cache": f"{tmp_path / 'cache'} is writable"}
    for d, why in unsafe.items():   # the dir it names, one above that, and the dir the link is in
        d.chmod(0o777)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
            assert miopen_db.owned_user_db_dir() == homes.temp, d
        assert why in caplog.text
        d.chmod(0o755)
    _owned_by_another(monkeypatch, link)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert miopen_db.owned_user_db_dir() == homes.temp
    assert f"({link} is a symlink)" in caplog.text


@pytest.mark.parametrize("sticky", [False, True])
def test_a_db_dir_below_a_dir_others_can_write_goes_to_the_temp_dir(homes, tmp_path, monkeypatch, caplog, sticky):
    """Moving a directory aside takes write access to the one it is in, so every directory above
    M*'s counts, unless it is sticky (as /tmp is), where only an entry's owner may move it."""
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o1777 if sticky else 0o777)
    (shared / "cache").mkdir()
    (shared / "cache").chmod(0o755)
    monkeypatch.setenv("XDG_CACHE_HOME", str(shared / "cache"))
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        owned = miopen_db.owned_user_db_dir()
    if sticky:
        assert owned == shared / "cache" / "mstar" / "miopen" and not caplog.records
    else:
        assert owned == homes.temp
        assert f"({shared} is writable by other users)" in caplog.text


def test_m_star_s_db_dir_is_named_by_its_real_path(homes, tmp_path, monkeypatch):
    """Its symlinks resolved, so whoever may change one can't move it after it is checked."""
    for name in ("realcache", "realtmp"):
        (tmp_path / name).mkdir()
        (tmp_path / name).chmod(0o755)
        (tmp_path / f"link-{name}").symlink_to(tmp_path / name)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "link-realcache"))
    assert miopen_db.owned_user_db_dir() == tmp_path / "realcache" / "mstar" / "miopen"
    monkeypatch.setenv("TMPDIR", str(tmp_path / "link-realtmp"))
    monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: False)
    assert miopen_db.owned_user_db_dir() == tmp_path / "realtmp" / f"mstar-miopen-{os.getuid()}"


def test_a_cache_dir_that_can_t_be_made_or_written_sends_the_db_to_the_temp_dir(homes, tmp_path, monkeypatch, caplog):
    """A container whose HOME is /, say, or a read-only home."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(_db(tmp_path / "a-file", b"") / "cache"))
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert miopen_db.owned_user_db_dir() == homes.temp
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode: Path(path) != homes.owned and access(path, mode))
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert miopen_db.owned_user_db_dir() == homes.temp
    assert [r.levelname for r in caplog.records] == ["INFO", "INFO"]
    assert f"not {homes.owned} (not writable)" in caplog.records[1].getMessage()


@pytest.mark.parametrize("open_dir", ["tmp", "above tmp"])
def test_no_db_dir_where_neither_the_cache_nor_the_temp_dir_is_safe(homes, tmp_path, monkeypatch, caplog, open_dir):
    homes.owned.parent.mkdir()
    homes.owned.parent.chmod(0o777)
    if open_dir == "tmp":
        unsafe = tmp_path / "tmp"
        temp = homes.temp
    else:
        unsafe = tmp_path / "open"
        (unsafe / "tmp").mkdir(parents=True)
        (unsafe / "tmp").chmod(0o755)
        monkeypatch.setenv("TMPDIR", str(unsafe / "tmp"))
        temp = unsafe / "tmp" / homes.temp.name
    unsafe.chmod(0o777)   # not sticky: anyone can rename what is in it
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert miopen_db.owned_user_db_dir() is None
        assert miopen_db.user_db_env() == {}
    # once, and no line saying the db goes in the temp dir: why neither dir is used
    (record,) = caplog.records
    assert record.levelname == "WARNING" and record.getMessage() == (
        f"MIOpen: not using {temp} for its user db: {unsafe} is writable by other users; "
        f"nor {homes.owned}: {homes.owned.parent} is writable by other users"
    )
    assert not temp.exists()


def test_a_temp_dir_this_user_can_t_write_is_not_used(homes, monkeypatch, caplog):
    """A read-only filesystem, say: MIOpen could record nothing there."""
    monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: False)   # so the cache dir isn't used
    access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode: Path(path) != homes.temp and access(path, mode))
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert miopen_db.owned_user_db_dir() is None
        assert miopen_db.user_db_env() == {}
    (record,) = caplog.records
    assert record.levelname == "WARNING" and record.getMessage() == (
        f"MIOpen: not using {homes.temp} for its user db: not writable; nor {homes.owned}: off a local filesystem"
    )


def test_m_star_s_dir_must_be_this_user_s_and_root_may_own_those_above_and_the_temp_dir(homes, tmp_path, monkeypatch):
    seen = {}
    unsafe = miopen_db._unsafe_dir

    def checked(path, owners):
        seen[path] = owners
        return unsafe(path, owners)

    monkeypatch.setattr(miopen_db, "_unsafe_dir", checked)
    assert miopen_db.owned_user_db_dir() == homes.owned
    monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: False)
    assert miopen_db.owned_user_db_dir() == homes.temp
    uid = os.getuid()
    assert seen == {
        homes.owned.parent: (uid,), tmp_path / "cache": (uid, 0), tmp_path: (uid, 0), tmp_path / "tmp": (uid, 0),
    }


def test_m_star_makes_its_cache_dir_writable_by_this_user_alone(homes):
    """With a umask of 002 and a group shared with other users, M*'s dir stays in the cache."""
    umask = os.umask(0o002)
    try:
        assert miopen_db.owned_user_db_dir() == homes.owned
    finally:
        os.umask(umask)
    assert stat.S_IMODE(homes.owned.parent.stat().st_mode) == 0o755


@pytest.mark.parametrize("private_group", [True, False])
def test_a_group_writable_cache_dir_is_used_only_if_the_group_is_this_user_s(homes, monkeypatch, private_group):
    """M*'s engine makes $XDG_CACHE_HOME/mstar (for Inductor) before the db dir is asked for, with
    the umask: 002 where each user has a private group (Debian, Ubuntu, RHEL), which lets no
    other user in."""
    monkeypatch.setattr(miopen_db, "_private_group", lambda gid: private_group)
    umask = os.umask(0o002)
    try:
        (homes.owned.parent / "torchinductor").mkdir(parents=True)
    finally:
        os.umask(umask)
    assert stat.S_IMODE(homes.owned.parent.stat().st_mode) == 0o775
    assert miopen_db.owned_user_db_dir() == (homes.owned if private_group else homes.temp)


def test_a_dir_is_safe_only_if_no_other_user_can_write_it(tmp_path, monkeypatch):
    monkeypatch.setattr(miopen_db, "_private_group", lambda gid: False)
    uid = os.getuid()
    d = tmp_path / "d"
    d.mkdir()
    d.chmod(0o755)
    assert miopen_db._unsafe_dir(d, (uid,)) is None
    for mode in (0o775, 0o757, 0o777):
        d.chmod(mode)
        assert miopen_db._unsafe_dir(d, (uid,)) == f"{d} is writable by other users"
    d.chmod(0o1777)   # sticky: only an entry's owner may rename it
    assert miopen_db._unsafe_dir(d, (uid,)) is None
    d.chmod(0o775)
    monkeypatch.setattr(miopen_db, "_private_group", lambda gid: gid == d.stat().st_gid)
    assert miopen_db._unsafe_dir(d, (uid,)) is None   # its group is this user's alone
    d.chmod(0o757)
    assert miopen_db._unsafe_dir(d, (uid,)) == f"{d} is writable by other users"
    d.chmod(0o755)
    link = tmp_path / "link"
    link.symlink_to(d)
    assert miopen_db._unsafe_dir(link, (uid,)) == f"{link} is a symlink"
    assert miopen_db._unsafe_dir(_db(tmp_path / "f", b""), (uid,)) == f"{tmp_path / 'f'} is not a directory"
    assert "No such file" in miopen_db._unsafe_dir(tmp_path / "missing", (uid,))
    assert miopen_db._unsafe_dir(d, (uid + 1,)) == f"user {uid} owns {d}"
    assert miopen_db._unsafe_dir(d, (uid + 1, uid)) is None


def _acl(*entries):
    """A ``system.posix_acl_access`` value: version 2, then (tag, permissions, id) entries."""
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)


_NO_ID = 0xFFFFFFFF


def test_a_dir_whose_acl_lets_another_user_write_is_not_safe(tmp_path, monkeypatch):
    """A named user or group of the dir's ACL may write it where the ACL's mask, the mode's group
    bits, lets them; its owning group being this user's alone doesn't keep them out."""
    monkeypatch.setattr(miopen_db, "_private_group", lambda gid: True)
    uid = os.getuid()
    d = tmp_path / "d"
    d.mkdir()
    acl = None
    getxattr = os.getxattr

    def acl_of(path, attribute, *, follow_symlinks=True):
        if Path(path) == d and attribute == "system.posix_acl_access" and acl is not None:
            return acl
        return getxattr(path, attribute, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "getxattr", acl_of)
    owner, group, mask, other = (0x01, 0o7, _NO_ID), (0x04, 0o5, _NO_ID), (0x10, 0o7, _NO_ID), (0x20, 0o5, _NO_ID)
    d.chmod(0o775)   # the group bits: the mask, rwx
    for named, safe in [
        ((0x02, 0o7, uid + 1), False),   # another user may write
        ((0x08, 0o7, 4242), False),      # a named group may write
        ((0x02, 0o5, uid + 1), True),    # another user may only read
        ((0x02, 0o7, uid), True),        # this user, named
    ]:
        acl = _acl(owner, named, group, mask, other)
        assert (miopen_db._unsafe_dir(d, (uid,)) is None) == safe, named
    acl = _acl(owner, (0x02, 0o7, uid + 1), group, (0x10, 0o5, _NO_ID), other)
    d.chmod(0o755)   # a mask without write: no named entry may write
    assert miopen_db._unsafe_dir(d, (uid,)) is None
    d.chmod(0o775)
    acl = b"\x02\x00\x00\x00\x01"   # cut short: counts as one that lets others write
    assert miopen_db._unsafe_dir(d, (uid,)) == f"{d} is writable by other users"
    acl = None
    assert miopen_db._unsafe_dir(d, (uid,)) is None


def test_the_dirs_above_are_checked_nearest_first_up_to_the_root(tmp_path, monkeypatch):
    monkeypatch.setattr(miopen_db, "_private_group", lambda gid: False)
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    for d in (deep, deep.parent, deep.parent.parent):
        d.chmod(0o777)
    assert miopen_db._unsafe_above(deep, top=tmp_path) == f"{tmp_path / 'a' / 'b'} is writable by other users"
    for d in (deep.parent, deep.parent.parent):
        d.chmod(0o755)
    assert miopen_db._unsafe_above(deep, top=tmp_path) is None
    # past tmp_path: the host's dirs, which must belong to this user or root
    seen = []
    unsafe = miopen_db._unsafe_dir

    def checked(path, owners):
        seen.append((path, owners))
        return unsafe(path, owners)

    monkeypatch.setattr(miopen_db, "_unsafe_dir", checked)
    miopen_db._unsafe_above(deep)
    assert [path for path, _ in seen[:3]] == [deep.parent, deep.parent.parent, tmp_path]
    assert seen[-1][0] == Path("/") or miopen_db._unsafe_dir(seen[-1][0], (os.getuid(), 0)) is not None
    assert {owners for _, owners in seen} == {(os.getuid(), 0)}


def test_a_user_private_group_is_the_user_s_alone(monkeypatch):
    user = SimpleNamespace(pw_name="kv", pw_uid=1000, pw_gid=1000)
    accounts = [SimpleNamespace(pw_name="root", pw_uid=0, pw_gid=0), user,
                SimpleNamespace(pw_name="kv-alias", pw_uid=1000, pw_gid=1000),   # the same uid
                SimpleNamespace(pw_name="bob", pw_uid=1001, pw_gid=1001)]
    groups = {1000: SimpleNamespace(gr_name="kv", gr_mem=[]), 1001: SimpleNamespace(gr_name="team", gr_mem=["kv"]),
              1002: SimpleNamespace(gr_name="kv", gr_mem=[])}
    monkeypatch.setattr(miopen_db.pwd, "getpwuid", lambda uid: user)
    monkeypatch.setattr(miopen_db.pwd, "getpwall", lambda: accounts)
    monkeypatch.setattr(miopen_db.grp, "getgrgid", lambda gid: groups[gid])
    assert miopen_db._private_group(1000)
    groups[1000].gr_mem = ["kv"]
    assert miopen_db._private_group(1000)
    accounts[-1].pw_gid = 1000   # useradd -g kv bob: bob's primary group, which gr_mem doesn't list
    assert not miopen_db._private_group(1000)
    accounts[-1].pw_gid = 1001
    groups[1000].gr_mem = ["kv", "a-colleague"]
    assert not miopen_db._private_group(1000)
    groups[1000] = SimpleNamespace(gr_name="users", gr_mem=[])   # a primary group users share
    assert not miopen_db._private_group(1000)
    assert not miopen_db._private_group(1001)   # not the user's primary group
    assert not miopen_db._private_group(1002)   # nor this one, though it has the user's name
    assert not miopen_db._private_group(4242)   # no such group

    def nameless(uid):
        raise KeyError(uid)

    monkeypatch.setattr(miopen_db.pwd, "getpwuid", nameless)   # a uid with no name: a container's
    assert not miopen_db._private_group(1000)


def test_m_star_s_db_dir_is_this_user_s_alone(homes, tmp_path, monkeypatch, caplog):
    """MIOpen opens the db files it writes to every user, so the directory is what keeps them
    this user's: one with a wider mode is narrowed, and a symlink or another user's refused."""
    homes.owned.mkdir(parents=True)
    homes.owned.parent.chmod(0o755)   # whatever the umask
    homes.owned.chmod(0o755)
    assert miopen_db.owned_user_db_dir() == homes.owned
    assert stat.S_IMODE(homes.owned.stat().st_mode) == 0o700
    uid = os.getuid()
    with monkeypatch.context() as other_user, caplog.at_level(logging.WARNING, logger=miopen_db.__name__):
        other_user.setattr(os, "getuid", lambda: uid + 1)
        assert miopen_db._private_dir(homes.owned) is None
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


def test_no_seeding_without_a_safe_db_dir(mi300x, homes, tmp_path, caplog):
    """Neither the cache dir nor the temp dir is safe: MIOpen keeps its default dir, which gets
    no table, and the warning says how to name a dir."""
    homes.owned.parent.mkdir()
    for d in (homes.owned.parent, tmp_path / "tmp"):
        d.chmod(0o777)
    _db(homes.miopen_default / "miopen" / f"gfx942130.{VERSION}.ufdb.txt", b"p9=ConvOdd:1,0,ConvOdd\n")
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert "MIOPEN_USER_DB_PATH" not in os.environ
    assert not homes.owned.exists() and not homes.temp.exists()
    assert [r.levelname for r in caplog.records] == ["WARNING", "WARNING"]
    assert "set MIOPEN_USER_DB_PATH to one" in caplog.records[1].getMessage()
    assert sorted(p.name for p in (homes.miopen_default / "miopen").iterdir()) == [f"gfx942130.{VERSION}.ufdb.txt"]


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


def test_only_a_known_local_filesystem_counts_as_local():
    # statfs of the nearest existing parent, as MIOpen checks a db dir it hasn't made yet: procfs
    # here, read right (PROC_SUPER_MAGIC)
    assert miopen_db._fs_type(Path("/proc/not/made/yet")) == 0x9FA0
    assert miopen_db._on_local_fs(Path("/proc/not/made/yet")) is False   # not on the list
    assert miopen_db._on_local_fs(Path("/dev/shm/not/made/yet")) is True   # tmpfs
    # NFS, Lustre, GPFS, BeeGFS, an AMD cluster's shared /home1 and /work1, FUSE: shared, or not known local
    assert not {0x6969, 0x0BD00BD0, 0x47504653, 0x19830326, 0x18031977, 0x65735546} & miopen_db.LOCAL_FS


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


_KIND = {"symlink": stat.S_ISLNK, "fifo": stat.S_ISFIFO, "dir": stat.S_ISDIR}


def _odd(user, name):
    return {"db": user, "lock": miopen_db.lock_path(user), "stamp": user.with_name("u.txt.time")}[name]


def _is(path, odd):
    """Whether ``path``, as os.open or os.stat gets it (whole, or a name in a dir fd), is ``odd``."""
    return isinstance(path, (str, os.PathLike)) and os.fspath(path) in (str(odd), odd.name)


@pytest.mark.parametrize("kind", list(_KIND))
@pytest.mark.parametrize("name", ["db", "lock", "stamp"])
def test_merge_opens_and_replaces_only_regular_files(tmp_path, monkeypatch, name, kind):
    """Not through a symlink, and no FIFO or socket opened (it could block) or replaced: MIOpen
    keeps plain files there."""
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    theirs = _db(tmp_path / "theirs" / "f", b"theirs\n")
    theirs.chmod(0o644)
    user = tmp_path / "user" / "u.txt"
    odd = _odd(user, name)
    odd.parent.mkdir(parents=True)
    {"symlink": lambda: odd.symlink_to(theirs), "fifo": lambda: os.mkfifo(odd), "dir": odd.mkdir}[kind]()
    opened = []
    real_open = os.open

    def spy(path, flags, *args, **kwargs):
        if _is(path, odd) and not flags & os.O_CREAT:
            opened.append(path)
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as m, pytest.raises(OSError, match="not a regular file"):
        m.setattr(os, "open", spy)
        merge_missing(table, user)
    assert opened == []   # refused on its type alone
    assert theirs.read_bytes() == b"theirs\n" and _mode(theirs) == 0o644
    assert sorted(p.name for p in theirs.parent.iterdir()) == ["f"]
    assert _KIND[kind](os.lstat(odd).st_mode)   # still there, as it was
    assert name == "db" or not user.exists()   # nothing published


@pytest.mark.parametrize("name", ["db", "lock"])
def test_a_symlink_swapped_in_after_the_check_is_not_followed(tmp_path, monkeypatch, name):
    """The open itself refuses a symlink (O_NOFOLLOW): one can replace the file between the
    type check and the open."""
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    theirs = _db(tmp_path / "theirs" / "f", b"theirs\n")
    user = tmp_path / "user" / "u.txt"
    odd = _odd(user, name)
    odd.parent.mkdir(parents=True)
    odd.symlink_to(theirs)
    regular = os.stat(theirs)
    real_stat, real_lstat = os.stat, os.lstat
    with monkeypatch.context() as m, pytest.raises(OSError):
        # the check sees the regular file that was there before the swap
        m.setattr(os, "stat", lambda path, *a, **kw: regular if _is(path, odd) else real_stat(path, *a, **kw))
        m.setattr(os, "lstat", lambda path, *a, **kw: regular if _is(path, odd) else real_lstat(path, *a, **kw))
        merge_missing(table, user)
    assert theirs.read_bytes() == b"theirs\n"
    assert odd.is_symlink() and not user.with_name("u.txt.time").exists()


def test_merge_takes_no_lock_through_a_symlinked_lock_dir(tmp_path):
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    theirs = _db(tmp_path / "theirs" / "f", b"theirs\n")
    user = tmp_path / "user" / "u.txt"
    user.parent.mkdir()
    miopen_db.lock_path(user).parent.symlink_to(theirs.parent)
    with pytest.raises(OSError):
        merge_missing(table, user)
    assert sorted(p.name for p in theirs.parent.iterdir()) == ["f"]
    assert not user.exists()


@pytest.mark.parametrize("why", ["owner", "read-only", "acl"])
@pytest.mark.parametrize("name", ["db", "stamp"])
def test_merge_replaces_only_this_user_s_own_files(tmp_path, monkeypatch, name, why):
    """A replaced file gets this user as its owner and no ACL: another user's db (in a shared
    MIOPEN_USER_DB_PATH) is left alone, as are a read-only one and one with an ACL."""
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    user = _db(tmp_path / "user" / "u.txt", b"p0=mine\n")
    stamp = _db(tmp_path / "user" / "u.txt.time", b"1")
    held = {"db": user, "stamp": stamp}[name]
    if why == "owner":   # held, and only it, another user's, as the merge sees it
        read_file, existing = miopen_db._read_file, miopen_db._existing

        def theirs(st):
            fields = list(st[:10])
            fields[4] = os.getuid() + 1   # st_uid
            return os.stat_result(fields)

        def read_theirs(path):
            data, st = read_file(path)
            return data, (theirs(st) if path == held else st)

        def existing_theirs(path):
            st = existing(path)
            return theirs(st) if path == held and st is not None else st

        monkeypatch.setattr(miopen_db, "_read_file", read_theirs)
        monkeypatch.setattr(miopen_db, "_existing", existing_theirs)
    elif why == "read-only":
        held.chmod(0o444)
    else:
        getxattr = os.getxattr

        def acl(path, attribute, *, follow_symlinks=True):
            if Path(path) == held and attribute == "system.posix_acl_access":
                return b"\x02\x00\x00\x00"
            return getxattr(path, attribute, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(os, "getxattr", acl)
    with pytest.raises(miopen_db.ForeignFileError):
        merge_missing(table, user)
    assert user.read_bytes() == b"p0=mine\n" and stamp.read_bytes() == b"1"
    # with nothing to add, nothing is replaced, so nothing is refused
    assert merge_missing(_table(tmp_path / "t0.txt.gz", b"p0=theirs\n"), user) == (0, 1)


def test_a_replaced_file_keeps_its_group(tmp_path):
    """A db shared through a group: the new file would get this user's own group."""
    other = os.getegid() + 1000 if os.getuid() == 0 else next((g for g in os.getgroups() if g != os.getegid()), None)
    if other is None:
        pytest.skip("this user is in no second group")
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    user = _db(tmp_path / "user" / "u.txt", b"p0=mine\n")
    stamp = _db(tmp_path / "user" / "u.txt.time", b"1")
    for path in (user, stamp):
        os.chown(path, -1, other)
        path.chmod(0o660)
    assert merge_missing(table, user) == (1, 1)
    for path in (user, stamp):
        st = os.lstat(path)
        assert (st.st_gid, stat.S_IMODE(st.st_mode)) == (other, 0o660), path.name
    assert user.read_bytes() == b"p0=mine\np1=a\n"


def test_seeding_leaves_another_user_s_db_alone_and_says_so(mi300x, monkeypatch, caplog):
    user_db = _db(mi300x.user / f"gfx942130.{VERSION}.ufdb.txt", b"p1=ConvTheirs:0.3,0,ConvTheirs\n")
    uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: uid + 1)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert user_db.read_bytes() == b"p1=ConvTheirs:0.3,0,ConvTheirs\n"
    (record,) = caplog.records
    assert record.levelname == "INFO" and f"user {uid} owns {user_db}" in record.getMessage()


def test_a_write_cut_short_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = _db(tmp_path / "u.txt", b"p0=mine\n")

    def full_disk(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", full_disk)
    with pytest.raises(OSError, match="No space"):
        miopen_db._publish(path, b"p0=mine\np1=a\n", 0o644)
    assert path.read_bytes() == b"p0=mine\n"
    assert sorted(tmp_path.iterdir()) == [path]   # no temp file left


def _held_locks(monkeypatch):
    """The dbs whose :func:`miopen_lock` is held, as the code under test takes them."""
    held = []
    lock = miopen_db.miopen_lock

    @contextlib.contextmanager
    def tracked(db, *args, **kwargs):
        with lock(db, *args, **kwargs):
            held.append(db)
            try:
                yield
            finally:
                held.remove(db)

    monkeypatch.setattr(miopen_db, "miopen_lock", tracked)
    return held


def test_a_merge_deletes_what_a_killed_merge_left(tmp_path, monkeypatch):
    """A merge killed between writing its temp file and the rename (SIGKILL, a node going down)
    leaves the file beside the db. The next merge holds the db's lock, which the killed one held
    while the file existed, so it deletes this user's."""
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n")
    user = _db(tmp_path / "user" / "u.txt", b"p0=mine\n")
    left = [_db(user.with_name(".u.txt.k2j3h4ab.mstar"), b"p0=mine\np1"),
            _db(user.with_name(".u.txt.time.x8a9qq01.mstar"), b"12")]
    theirs = _db(user.with_name(".u.txt.zz00zz00.mstar"), b"")
    kept = [_db(user.with_name(".u.txt.other"), b""), _db(user.with_name(".v.txt.k2j3h4ab.mstar"), b""), theirs,
            user.with_name(".u.txt.dir.mstar"), user.with_name(".u.txt.link.mstar")]
    kept[3].mkdir()
    kept[4].symlink_to(user)
    _owned_by_another(monkeypatch, theirs)
    held = _held_locks(monkeypatch)
    unlinked = []
    unlink = os.unlink

    def spy(path, *args, **kwargs):
        unlinked.append((Path(path), list(held)))
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", spy)
    assert merge_missing(table, user) == (1, 1)
    assert sorted(unlinked) == sorted((path, [user]) for path in left)   # under the db's lock
    assert all(os.path.lexists(path) for path in kept)
    assert user.read_bytes() == b"p0=mine\np1=a\n"


@pytest.mark.parametrize("fails", ["stamp", "db"])
def test_a_merge_cut_short_adds_nothing_and_the_next_one_adds_all(tmp_path, monkeypatch, fails):
    """The stamp goes first: a db with the table's records always has a stamp newer than any
    MIOpen read of the db before them."""
    table = _table(tmp_path / "t.txt.gz", b"p1=a\n", b"p2=b\n")
    user = _db(tmp_path / "user" / "u.txt", b"p0=mine\n")
    publish = miopen_db._publish

    def full_disk(path, data, *args):
        if path.name.endswith(".time") == (fails == "stamp"):
            raise OSError(errno.ENOSPC, "No space left on device")
        publish(path, data, *args)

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
    monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: True)  # tmp_path may be on NFS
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


_NAME_300X = f"gfx942130.{VERSION}"


def _default_dbs(homes):
    """MIOpen's dbs in ~/.config/miopen, as a start before M* had its own dir left them."""
    default = homes.miopen_default / "miopen"
    return (_db(default / f"{_NAME_300X}.ufdb.txt", b"p1=ConvMine:0.3,0,ConvMine\n", b"p9=ConvOdd:1,0,ConvOdd\n"),
            _db(default / f"{_NAME_300X}.udb.txt", b"p1=ConvMine:tuned\n"))


def test_the_first_start_in_m_star_s_dir_takes_over_miopen_s_former_dbs(mi300x, homes, monkeypatch, caplog):
    """Before M* had a dir of its own, MIOpen kept its find-db (the convs it timed) and perf-db
    (the tuning the user saved) in ~/.config/miopen. The first start in M*'s dir copies them in,
    each under its lock and reading the source under the source's, and the table adds only what
    they lack; later starts take nothing over, and the source is left as it was."""
    find, perf = _default_dbs(homes)
    held = _held_locks(monkeypatch)
    reads = []
    read_file = miopen_db._read_file

    def read(path):
        reads.append((path, list(held)))
        return read_file(path)

    monkeypatch.setattr(miopen_db, "_read_file", read)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) == (1, 2)
    mine_find, mine_perf = homes.owned / find.name, homes.owned / perf.name
    assert mine_find.read_bytes() == b"p1=ConvMine:0.3,0,ConvMine\np9=ConvOdd:1,0,ConvOdd\np2=ConvB:0.2,0,ConvB\n"
    assert mine_perf.read_bytes() == b"p1=ConvMine:tuned\n"
    assert (find, [mine_find, find]) in reads and (perf, [mine_perf, perf]) in reads
    lines = [r.getMessage() for r in caplog.records]
    assert f"took over the 2 records of {find}, where MIOpen kept them before, into {mine_find}" in lines[0]
    assert f"took over the 1 records of {perf}" in lines[1] and "added 1 of the 2 records" in lines[2]
    assert find.read_bytes() == b"p1=ConvMine:0.3,0,ConvMine\np9=ConvOdd:1,0,ConvOdd\n"
    assert sorted(p.name for p in find.parent.iterdir()) == sorted(["miopen-lockfiles", find.name, perf.name])
    _db(find, b"p1=ConvMine:0.3,0,ConvMine\np3=ConvLater:2,0,ConvLater\n")
    assert seed_user_db(0, mi300x.tables) == (0, 2)
    assert b"p3=" not in mine_find.read_bytes()


@pytest.mark.parametrize(
    "case", ["named dir", "another user's", "a symlink", "off a local filesystem", "a lock held too long"])
def test_miopen_s_former_dbs_are_taken_over_only_into_m_star_s_dir_and_only_this_user_s(
        mi300x, homes, tmp_path, monkeypatch, caplog, case):
    """A dir the user names held MIOpen's dbs before too; a db another user wrote, or a symlink
    to another file, is not taken in; off a local filesystem the locks may not keep MIOpen out;
    and a source whose lock another program holds too long is left for the next start."""
    find, perf = _default_dbs(homes)
    db_dir = homes.owned
    if case == "named dir":
        monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(mi300x.user))
        db_dir = mi300x.user
    elif case == "another user's":
        for path in (find, perf):
            _owned_by_another(monkeypatch, path)
        read_file = miopen_db._read_file

        def read_theirs(path):
            data, st = read_file(path)
            if path in (find, perf):
                fields = list(st[:10])
                fields[4] = os.getuid() + 1
                st = os.stat_result(fields)
            return data, st

        monkeypatch.setattr(miopen_db, "_read_file", read_theirs)
    elif case == "a symlink":
        for path in (find, perf):
            real = _db(tmp_path / "elsewhere" / path.name, path.read_bytes())
            path.unlink()
            path.symlink_to(real)
    elif case == "off a local filesystem":
        default = homes.miopen_default / "miopen"
        monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: default not in (path, *path.parents))
    else:
        lock = miopen_db.miopen_lock

        def busy(db, *args, **kwargs):
            if db in (find, perf):
                raise TimeoutError(f"{db} is still locked after 60 s")
            return lock(db, *args, **kwargs)

        monkeypatch.setattr(miopen_db, "miopen_lock", busy)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) == (2, 2)
    assert (db_dir / find.name).read_bytes() == b"p1=ConvA:0.1,0,ConvA\np2=ConvB:0.2,0,ConvB\n"
    assert not (db_dir / perf.name).exists()
    assert case != "named dir" or not homes.owned.exists()   # M*'s dir isn't even made
    # a refused source is said at INFO, as each start asks again: M*'s perf-db often never exists;
    # a failure, such as a lock held too long, is a warning
    levels = [r.levelname for r in caplog.records]
    assert levels == {"another user's": ["INFO"] * 3, "a symlink": ["INFO"] * 3,
                      "a lock held too long": ["WARNING", "WARNING", "INFO"]}.get(case, ["INFO"])
    if case == "a symlink":
        assert "not a regular file" in caplog.records[0].getMessage()
    if case == "a lock held too long":
        assert f"could not take over {find} into {db_dir / find.name}: {find} is still locked" in (
            caplog.records[0].getMessage())
    if case == "another user's":
        assert f"not taking over {find}: user {os.getuid() + 1} owns {find}" in caplog.records[0].getMessage()


def test_a_start_that_took_over_miopen_s_former_db_is_not_a_first_one(mi300x, homes, monkeypatch, caplog):
    """No table for this GPU, but MIOpen's former db for it: the start takes it over and gets no
    first-start warning, as its convs are recorded."""
    monkeypatch.setattr(miopen_db, "_prepared", set())
    monkeypatch.setattr(torch.version, "hip", "7.2")
    mi300x.props.multi_processor_count = 80   # an MI308X, which gets no table
    name = f"gfx94250.{VERSION}"
    _db(homes.miopen_default / "miopen" / f"{name}.ufdb.txt", b"p1=ConvMine:0.3,0,ConvMine\n")
    assert miopen_db.prepare_user_db(torch.device("cuda", 0)) is None
    assert (homes.owned / f"{name}.ufdb.txt").read_bytes() == b"p1=ConvMine:0.3,0,ConvMine\n"
    mi300x.props.multi_processor_count = 38   # nor anything to take over for this one: a first start
    assert miopen_db.prepare_user_db(torch.device("cuda", 0)) == f"gfx942_38.{VERSION}"


@pytest.mark.parametrize("where", ["the temp dir", "a symlink's dir"])
def test_a_take_over_goes_to_m_star_s_dir_wherever_it_is(mi300x, homes, tmp_path, where):
    """M*'s dir is the temp dir where the cache is refused, and the dir a symlink of this user's at
    $XDG_CACHE_HOME/mstar names: the dir that MIOPEN_USER_DB_PATH names is M*'s all the same."""
    find, perf = _default_dbs(homes)
    if where == "the temp dir":
        homes.owned.parent.mkdir()
        homes.owned.parent.chmod(0o775)   # a group not this user's alone may write it
        owned = homes.temp
    else:
        real = tmp_path / "data" / "mstar"
        real.mkdir(parents=True)
        for d in (real, real.parent):
            d.chmod(0o755)
        homes.owned.parent.symlink_to(real)
        owned = real / "miopen"
    assert seed_user_db(0, mi300x.tables) == (1, 2)
    assert os.environ["MIOPEN_USER_DB_PATH"] == str(owned)
    assert (owned / find.name).read_bytes() == find.read_bytes() + b"p2=ConvB:0.2,0,ConvB\n"
    assert (owned / perf.name).read_bytes() == perf.read_bytes()


def test_a_take_over_another_start_made_meanwhile_is_left_alone(mi300x, homes, monkeypatch):
    """Two starts at once: the one that gets M*'s db's lock second finds the db there, and copies
    nothing into it."""
    find, perf = _default_dbs(homes)
    lock = miopen_db.miopen_lock

    @contextlib.contextmanager
    def raced(db, *args, **kwargs):
        with lock(db, *args, **kwargs):
            if db.parent == homes.owned and not db.exists():   # the other start's copy, just done
                _db(db, b"p5=ConvOther:1,0,ConvOther\n")
            yield

    monkeypatch.setattr(miopen_db, "miopen_lock", raced)
    assert seed_user_db(0, mi300x.tables) == (2, 2)
    assert (homes.owned / find.name).read_bytes() == (
        b"p5=ConvOther:1,0,ConvOther\np1=ConvA:0.1,0,ConvA\np2=ConvB:0.2,0,ConvB\n")
    assert (homes.owned / perf.name).read_bytes() == b"p5=ConvOther:1,0,ConvOther\n"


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


def test_a_db_off_a_local_filesystem_is_not_seeded(mi300x, monkeypatch, caplog):
    """A POSIX lock there may not keep out MIOpen on other hosts, which also lock with a hard link."""
    monkeypatch.setattr(miopen_db, "_on_local_fs", lambda path: path != mi300x.user)
    with caplog.at_level(logging.INFO, logger=miopen_db.__name__):
        assert seed_user_db(0, mi300x.tables) is None
    assert not mi300x.user.exists()
    (record,) = caplog.records
    assert record.levelname == "INFO" and "not on a local filesystem" in record.getMessage()


def test_a_start_without_a_table_still_points_miopen_at_m_star_s_dir(mi300x, homes, monkeypatch):
    """A GPU no table is shipped for, under a build M* seeds: MIOpen's records go to M*'s dir all
    the same, where the next start finds them."""
    mi300x.props.multi_processor_count = 80   # an MI308X
    assert seed_user_db(0, mi300x.tables) is None
    assert os.environ["MIOPEN_USER_DB_PATH"] == str(homes.owned) and homes.owned.is_dir()


def test_a_build_whose_db_lock_is_not_known_keeps_miopen_s_default_dir(mi300x, homes, monkeypatch):
    """M* seeds no such build, and can't take over what it recorded in ~/.config/miopen without
    its lock, so MIOpen keeps that dir, where a later start finds its records."""
    other = "HIP.3_5_1_0123456789"
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: other)
    assert miopen_db.owned_user_db_dir() is None and miopen_db.user_db_env() == {}
    assert seed_user_db(0, mi300x.tables) is None
    assert "MIOPEN_USER_DB_PATH" not in os.environ and not homes.owned.exists()
    assert miopen_db.untabled_first_start(0, mi300x.tables) == f"gfx942130.{other}"
    name = f"gfx942130.{other}.ufdb.txt"
    _db(homes.miopen_default / "miopen" / name, b"p1=ConvMine:0.3,0,ConvMine\n")
    assert miopen_db.untabled_first_start(0, mi300x.tables) is None   # a later start
    # M*'s dir named by hand: still nothing taken over, under a lock this build may not take
    homes.owned.mkdir(mode=0o700, parents=True)
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(homes.owned))
    assert seed_user_db(0, mi300x.tables) is None
    assert list(homes.owned.iterdir()) == []


@pytest.mark.parametrize("networked", [False, True])
def test_a_first_start_looks_for_miopen_s_db_where_miopen_keeps_it(mi300x, homes, tmp_path, monkeypatch, networked):
    """MIOPEN_USER_DB_PATH unset, as for a build M* doesn't seed: MIOpen keeps its dbs in
    ~/.config/miopen, or in the temp dir itself where that is on a filesystem MIOpen counts as
    networked (NFS here)."""
    build = "HIP.3_5_1_0123456789"
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: build)
    default = homes.miopen_default / "miopen"
    fs_type = miopen_db._fs_type
    monkeypatch.setattr(miopen_db, "_fs_type", lambda path: 0x6969 if networked and path == default else fs_type(path))
    kept, unread = (tmp_path / "tmp", default) if networked else (default, tmp_path / "tmp")
    name = f"gfx942130.{build}.ufdb.txt"
    _db(unread / name, b"p1=ConvMine:0.3,0,ConvMine\n")
    assert miopen_db.untabled_first_start(0, mi300x.tables) == f"gfx942130.{build}"
    _db(kept / name, b"p1=ConvMine:0.3,0,ConvMine\n")
    assert miopen_db.untabled_first_start(0, mi300x.tables) is None   # a later start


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


class _StopError(Exception):
    """Raised by a build's or load's next step, so nothing after it runs."""


def _stop(*args, **kwargs):
    raise _StopError


@pytest.mark.parametrize("conv, untabled, seen", [
    (True, "gfx942130.X", ["prepare cuda", "build", "warn gfx942130.X"]),
    (False, "gfx942130.X", ["prepare cuda", "build"]),
    (True, None, ["prepare cuda", "build"]),
])
def test_a_worker_prepares_miopen_s_db_before_it_builds_a_node(monkeypatch, conv, untabled, seen):
    """A node's constructor may run convs (LTX's vae_compile), and MIOpen reads
    ``MIOPEN_USER_DB_PATH`` at its first: the db is prepared before any node is built, and the
    first-start warning comes after, once the nodes show whether one holds a conv layer."""
    from mstar.distributed.communication import WorkerParallelGroups
    from mstar.testing_utils.model import StubModel
    from mstar.worker import engine_manager

    events = []

    class _Model(StubModel):
        def get_submodule(self, node_name, device, **kwargs):
            events.append("build")
            return _Node(conv)

    monkeypatch.setattr(engine_manager, "prepare_user_db", lambda dev: events.append(f"prepare {dev.type}") or untabled)
    monkeypatch.setattr(miopen_db, "warn_untabled", lambda name: events.append(f"warn {name}"))
    monkeypatch.setattr(engine_manager, "_refuse_split_combined_walks", _stop)
    with pytest.raises(_StopError):
        engine_manager.EngineManager.build(
            node_names={"n"}, device=torch.device("cuda"),
            model_config={"node_groups": [{"node_names": ["n"], "ranks": [0]}]},
            parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
            transfer_engine_info=None, model=_Model(), graph_runtime=SimpleNamespace(),
        )
    assert events == seen


def test_an_engine_given_built_nodes_prepares_miopen_s_db_first(monkeypatch):
    """A caller that builds its nodes itself and loads them into an engine: the db is prepared
    before the warmup's convs (a no-op where the worker's build prepared it)."""
    from mstar.engine import engine as engine_module

    events = []
    monkeypatch.setattr(engine_module, "prepare_user_db", lambda dev: events.append(f"prepare {dev.type}") or "gfx.X")
    monkeypatch.setattr(miopen_db, "warn_untabled", lambda name: events.append(f"warn {name}"))
    monkeypatch.setattr(engine_module, "DeviceCapability", SimpleNamespace(of=_stop))   # the load's next step
    with pytest.raises(_StopError):
        engine_module.Engine(graph_runtime=None).load_model(
            {"n": _Node(True)}, specs=[], parallel_groups=None, device=torch.device("cpu"), transfer_engine_info=None,
        )
    assert events == ["prepare cpu", "warn gfx.X"]


def test_miopen_s_db_is_prepared_once_and_only_on_a_rocm_gpu(mi300x, homes, monkeypatch):
    """The path first, so the seeding and the first-start check see M*'s dir, then once per db
    and dir however many callers ask (a worker's build, then its engine's load). On NVIDIA (a
    build without HIP) and CPU, nothing at all."""
    seen = []
    monkeypatch.setattr(miopen_db, "_prepared", set())
    monkeypatch.setattr(miopen_db, "untabled_first_start",
                        lambda dev: seen.append(("untabled?", os.environ.get("MIOPEN_USER_DB_PATH"))) or "gfx.X")
    monkeypatch.setattr(miopen_db, "seed_user_db",
                        lambda dev: seen.append(("seed", os.environ.get("MIOPEN_USER_DB_PATH"))))
    with monkeypatch.context() as no_device:
        # neither asks the device, nor the loaded MIOpen, nor makes a dir
        no_device.setattr(torch.cuda, "get_device_properties", lambda *args: pytest.fail("asked the device"))
        no_device.setattr(miopen_db, "miopen_db_version", lambda: pytest.fail("read the MIOpen build"))
        no_device.setattr(miopen_db, "owned_user_db_dir", lambda: pytest.fail("made a db dir"))
        no_device.setattr(torch.version, "hip", None)
        assert miopen_db.prepare_user_db(torch.device("cuda", 0)) is None
        no_device.setattr(torch.version, "hip", "7.0.51831")
        assert miopen_db.prepare_user_db(torch.device("cpu")) is None
    assert seen == [] and "MIOPEN_USER_DB_PATH" not in os.environ
    monkeypatch.setattr(torch.version, "hip", "7.0.51831")
    assert miopen_db.prepare_user_db(torch.device("cuda", 0)) == "gfx.X"
    # the first-start check after the seeding, which may take over MIOpen's former db
    assert seen == [("seed", str(homes.owned)), ("untabled?", str(homes.owned))]
    assert miopen_db.prepare_user_db(torch.device("cuda", 0)) is None
    assert len(seen) == 2
    # another db (another MIOpen build loaded, say) is prepared in its turn
    monkeypatch.setattr(miopen_db, "miopen_db_version", lambda: "HIP.3_5_2_cd957402")
    assert miopen_db.prepare_user_db(torch.device("cuda", 0)) == "gfx.X"
    assert len(seen) == 4
    # and so is the same db in another dir: an engine whose caller named one before its load
    monkeypatch.setenv("MIOPEN_USER_DB_PATH", str(mi300x.user))
    assert miopen_db.prepare_user_db(torch.device("cuda", 0)) == "gfx.X"
    assert seen[4:] == [("seed", str(mi300x.user)), ("untabled?", str(mi300x.user))]
