"""MIOpen's find results kept as tables per chip and MIOpen build, and the seeding of MIOpen's
user find-db from them. What a start gets from this, and how to turn it off, is in
docs/mintlify/cold-start.mdx (compile-cache).

On ROCm torch runs every convolution through MIOpen's find, which picks a solver for each new
conv problem by timing the ones that apply, and keeps the timings in its user find-db
(``*.ufdb.txt``, one ``key=value`` record per conv problem). A find that has the problem's
record takes its fastest solver and times nothing, in a new process too: it builds only that
solver's kernel.

MIOpen names the file for the device and its own build (:func:`db_basename`,
:func:`miopen_db_version`), as ``gfx942130.HIP.3_5_1_dabb6df2b9.ufdb.txt`` for a gfx942 with
0x130 = 304 CUs under the MIOpen in torch 2.12.1's ROCm 7.2 wheel, and reads only the file named
for itself. A find table is such a file, gzipped, in the ``miopen/`` dir of each kernel-table
directory (:func:`table_path`, :func:`mstar.kernels.table.table_dirs`): the find-db that cold
starts wrote on the chip it is named for (``python -m benchmark.kernels.miopen_table`` makes
one). Tables hold no perf-db (``*.udb.txt``, the solvers' parameters that MIOpen's exhaustive
search tunes): on an MI300X that search takes hours for Kokoro's convs.

:func:`seed_user_db` adds the tables' records to MIOpen's user find-db, only for the problems it
lacks: a record MIOpen wrote is never replaced. For a build in :data:`LOCKED_IN_DB_DIR`, the
only kind it seeds, that db is in a directory M* owns (:func:`owned_user_db_dir`) unless
``MIOPEN_USER_DB_PATH`` says otherwise, not the ``~/.config/miopen`` every MIOpen program
under the home reads; the first start there takes over the dbs MIOpen kept in
``~/.config/miopen`` before (:func:`take_over_default_dbs`). Another build keeps MIOpen's
default. A start does all this through :func:`prepare_user_db`, before it builds its nodes,
the one place that sets ``MIOPEN_USER_DB_PATH``.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import functools
import gzip
import logging
import mmap
import os
import re
import stat
import tempfile
import time
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import torch

from mstar.kernels.table import table_dirs
from mstar.platforms.interface import loaded_rocm_library
from mstar.utils.cache_home import user_cache_dir

logger = logging.getLogger(__name__)

# a find table is <dir>/miopen/<db name>.ufdb.txt.gz in each of table_dirs() (table_path)
TABLE_SUBDIR = "miopen"
TABLE_SUFFIX = ".ufdb.txt.gz"
# "0" (or false, no, off) turns the seeding off, and with it M*'s own user-db directory
SEED_VAR = "MSTAR_MIOPEN_SEED"
# The MIOpen builds whose db lock this module takes (`lock_path`), by build string. The one in
# torch 2.12.1's ROCm 7.2 wheel locks <db dir>/miopen-lockfiles/<db name>.lock (lock_file.cpp at
# rocm-libraries dabb6df2b9). ROCm 7.0's and 7.1's MIOpen, 3.5.0 and also 3.5.1, and the later
# develop builds lock <temp dir>/miopen-lockfiles/<md5 of the db dir>_<db name>.lock, so the
# version number doesn't say which; a build seeds only once it is checked and listed here.
LOCKED_IN_DB_DIR = frozenset({"HIP.3_5_1_dabb6df2b9"})
# how a MIOpen build names its databases: "<backend>.<major>_<minor>_<patch>_<git hash>"
_VERSION = re.compile(rb"\0((?:HIP|OpenCL)\.\d+_\d+_\d+_[0-9A-Za-z]*)\0")
# statfs f_type of the filesystems known to be local, where a POSIX lock keeps out every MIOpen
# that can reach the db: ext2/3/4, XFS, Btrfs, tmpfs, ramfs, overlayfs (containers), ZFS, F2FS,
# bcachefs. Anything else (NFS, Lustre, GPFS, BeeGFS, FUSE, ...) counts as shared.
LOCAL_FS = frozenset({
    0xEF53, 0x58465342, 0x9123683E, 0x01021994, 0x858458F6, 0x794C7630, 0x2FC12FC1, 0xF2F52010, 0xCA451A4E,
})
# statfs f_type of the filesystems MIOpen counts as networked (IsNetworked, expanduser.cpp): NFS,
# SMB, SMB2, CIFS, Coda, OCFS2, AFS, Lustre, Ceph. With MIOPEN_USER_DB_PATH unset and
# ~/.config/miopen on one, MIOpen keeps its user dbs in the temp dir (PrepareUserDbPath).
MIOPEN_NETWORKED_FS = frozenset({
    0x6969, 0x517B, 0xFE534D42, 0xFF534D42, 0x73757245, 0x7461636F, 0x5346414F, 0x0BD00BD0, 0x00C36400,
})
LOCK_TIMEOUT_S = 60.0  # as long as MIOpen waits for a db lock
# MIOpen's user databases for a device and build, in one directory: its find-db and its perf-db
USER_DB_SUFFIXES = (".ufdb.txt", ".udb.txt")


def db_basename(arch: str, compute_units: int) -> str:
    """MIOpen's name for a device's databases (``Handle::GetDbBasename``): the arch name without
    its target features, ``_xnack`` when XNACK is on, then the CU count, in decimal after ``_``
    up to 64 CUs and in hex beyond. ``gfx942:sramecc+:xnack-`` with 304 CUs is ``gfx942130``,
    with 38 ``gfx942_38``, and with ``xnack+`` ``gfx942_xnack130``."""
    db_id = arch.partition(":")[0] + ("_xnack" if ":xnack+" in arch else "")
    if compute_units <= 64:
        return f"{db_id}_{compute_units}"
    return f"{db_id}{compute_units:x}"


def _temp_dir() -> Path:
    """``std::filesystem::temp_directory_path()`` as libstdc++ resolves it."""
    for var in ("TMPDIR", "TMP", "TEMP", "TEMPDIR"):
        if os.environ.get(var):
            return Path(os.environ[var])
    return Path("/tmp")


def _home() -> str:
    """What MIOpen expands ``~`` to: ``HOME``, else (unset or ``/``) the temp directory."""
    home = os.environ.get("HOME", "")
    return home if home not in ("", "/") else str(_temp_dir())


def _fs_type(path: Path) -> int | None:
    """statfs's ``f_type`` for ``path``, or its nearest existing parent; None when statfs fails."""
    for _ in range(32):
        with contextlib.suppress(OSError):  # a parent we may not search: look further up
            if path.exists():
                break
        if path == path.parent:
            break
        path = path.parent
    buf = ctypes.create_string_buffer(256)  # struct statfs; f_type is its first field, a long
    if ctypes.CDLL(None, use_errno=True).statfs(os.fsencode(path), buf) != 0:
        return None
    return ctypes.c_long.from_buffer(buf).value & 0xFFFFFFFF


def _on_local_fs(path: Path) -> bool:
    """Whether ``path``, or its nearest existing parent, is on a filesystem in :data:`LOCAL_FS`;
    False when statfs fails."""
    return _fs_type(path) in LOCAL_FS


def seeding_on() -> bool:
    """Whether :data:`SEED_VAR` leaves the seeding on (the default)."""
    return os.environ.get(SEED_VAR, "").strip().lower() not in ("0", "false", "no", "off")


def _owned_path() -> Path:
    """``$XDG_CACHE_HOME/mstar/miopen``, beside the Inductor cache (``mstar.engine``)."""
    return user_cache_dir() / "mstar" / "miopen"


def _make_private(path: Path) -> None:
    """Keep ``path`` only if it is a directory, not a symlink, that this user owns and may write,
    and make it one only this user can enter (0700), as MIOpen opens the files it writes there
    to every user; else OSError."""
    if path.is_symlink():
        raise NotADirectoryError(errno.ENOTDIR, "a symlink", str(path))
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if st.st_uid != os.getuid():
            raise PermissionError(errno.EPERM, f"user {st.st_uid} owns it", str(path))
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    if not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, "not writable", str(path))


def owned_user_db_dir() -> Path | None:
    """The directory M* gives MIOpen for its user databases when ``MIOPEN_USER_DB_PATH`` is unset:
    ``$XDG_CACHE_HOME/mstar/miopen``, made as the Inductor cache is, so what it seeds stays out of
    MIOpen's default ``~/.config/miopen``; it must be a directory, not a symlink, that this user
    owns and may write, and is made this user's alone (:func:`_make_private`).

    None, so that MIOpen keeps its default dir: when seeding is off; when the loaded MIOpen build
    is not in :data:`LOCKED_IN_DB_DIR`, as M* seeds no other and can't take over its former dbs
    (:func:`take_over_default_dbs`) without knowing where it locks them; when the dir is off a
    local filesystem (:data:`LOCAL_FS`), where MIOpen keeps its own db out of a networked home;
    and, with a warning, when it can't be made or is refused."""
    if not seeding_on() or miopen_db_version() not in LOCKED_IN_DB_DIR:
        return None
    path: Path | str = "$XDG_CACHE_HOME/mstar/miopen"
    try:
        path = _owned_path()
        if not _on_local_fs(path):
            logger.info("MIOpen: %s is off a local filesystem, so MIOpen keeps its user db in its default dir", path)
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(FileExistsError):
            path.mkdir(mode=0o700)
        _make_private(path)
    except (OSError, RuntimeError) as e:   # no home, a read-only one, a symlink, another user's dir
        logger.warning("MIOpen: not using %s for its user db (%s); set MIOPEN_USER_DB_PATH to a dir of yours",
                       path, e.strerror if isinstance(e, OSError) and e.strerror else e)
        return None
    return path


def user_db_dir() -> Path:
    """The directory ``MIOPEN_USER_DB_PATH`` names, with ``~`` expanded as MIOpen does
    (``PrepareUserDbPath``, which uses the value as it is)."""
    return Path(os.environ["MIOPEN_USER_DB_PATH"].replace("~", _home()))


def loaded_miopen() -> Path | None:
    """The libMIOpen this process has mapped (torch's own, in a ROCm wheel), or None."""
    return loaded_rocm_library("libMIOpen.so")


def miopen_db_version(lib: Path | None = None) -> str | None:
    """The build string MIOpen puts in its user databases' names (``HIP.3_5_1_dabb6df2b9``), read
    from ``lib`` (default: the libMIOpen this process loaded); None when there is none to read."""
    lib = lib or loaded_miopen()
    if lib is None:
        return None
    try:
        st = os.stat(lib)
    except OSError:
        return None
    return _read_version(str(lib), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=8)
def _read_version(lib: str, *identity: int) -> str | None:
    """:func:`miopen_db_version`'s scan of a library of hundreds of MB, once per file (by its
    ``identity``) in a process, which asks for each start's seeding and its first-start check."""
    try:
        with open(lib, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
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


def lock_path(db: Path) -> Path:
    """The file the MIOpen builds in :data:`LOCKED_IN_DB_DIR` lock around reading and writing
    ``db``: ``miopen-lockfiles/<name>.lock`` in the same directory (other builds lock elsewhere)."""
    return db.parent / "miopen-lockfiles" / f"{db.name}.lock"


def _open_file(path: Path | str, flags: int, dir_fd: int | None = None) -> tuple[int, bool]:
    """Open ``path`` (in ``dir_fd``'s directory if given), never through a symlink and only as a
    regular file, creating it if missing (``O_EXCL``, so it is this call's); returns the fd and
    whether it was created."""
    flags |= os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    try:
        return os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=dir_fd), True
    except FileExistsError:
        # refused before it is opened: a FIFO or a device is not opened at all
        _regular(path, os.stat(path, dir_fd=dir_fd, follow_symlinks=False))
        fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        _regular(path, os.fstat(fd))
    except OSError:
        os.close(fd)
        raise
    return fd, False


class NotRegularFileError(OSError):
    """A symlink, FIFO, socket or device where MIOpen keeps a plain file (:func:`_regular`)."""


def _regular(path: Path | str, st: os.stat_result) -> os.stat_result:
    """``st``, if it is a regular file's; else :class:`NotRegularFileError` (EINVAL): a symlink,
    FIFO, socket or device where MIOpen keeps a plain file is never followed, opened, or replaced."""
    if not stat.S_ISREG(st.st_mode):
        raise NotRegularFileError(errno.EINVAL, "not a regular file", str(path))
    return st


def _existing(path: Path) -> os.stat_result | None:
    """``path``'s own stat (not a symlink's target's) if it is a regular file, None if it doesn't
    exist; else OSError (:func:`_regular`)."""
    try:
        return _regular(path, os.lstat(path))
    except FileNotFoundError:
        return None


def _read_file(path: Path) -> tuple[bytes, os.stat_result | None]:
    """``path``'s bytes and stat, or no bytes and None if it doesn't exist. Refuses anything but a
    regular file (:func:`_regular`), before it opens it."""
    if _existing(path) is None:
        return b"", None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    with open(fd, "rb") as f:
        st = _regular(path, os.fstat(fd))
        return f.read(), st


class ForeignFileError(Exception):
    """A db or stamp that :func:`merge_missing` won't replace: replacing it would take another
    user's file over, or drop its ACL."""


def _ours(path: Path, st: os.stat_result | None) -> None:
    """Raise :class:`ForeignFileError` unless ``path`` (``st``, None when missing) is missing or a
    file this user owns, may write, and that carries no POSIX ACL: a replaced file gets this user
    as its owner and only its mode and group back (:func:`_publish`)."""
    if st is None:
        return
    if st.st_uid != os.getuid():
        raise ForeignFileError(f"user {st.st_uid} owns {path}")
    if not st.st_mode & stat.S_IWUSR:
        raise ForeignFileError(f"{path} is read-only")
    try:
        os.getxattr(path, "system.posix_acl_access", follow_symlinks=False)
    except OSError:   # ENODATA: no ACL; ENOTSUP: none possible there
        return
    raise ForeignFileError(f"{path} has an ACL")


def _publish(path: Path, data: bytes, mode: int, gid: int | None = None) -> None:
    """Write ``data`` to a new file beside ``path`` and rename it over ``path``, as MIOpen rewrites
    a db: a reader sees the old file or the new one, and a write cut short (a full disk) leaves
    ``path`` as it was. The file gets ``mode``, and ``gid`` as its group (the one it replaces);
    its owner is this user."""
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".mstar")
    try:
        with open(fd, "wb") as f:
            f.write(data)
            f.flush()
            if gid is not None and gid != os.fstat(fd).st_gid:
                os.fchown(fd, -1, gid)
            os.fchmod(fd, mode)
            os.fsync(fd)
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


@contextlib.contextmanager
def miopen_lock(db: Path, timeout: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """Hold MIOpen's lock on ``db``, a POSIX record lock on :func:`lock_path` (MIOpen takes it
    through boost's ``file_lock``), so a MIOpen in another process doesn't read or write ``db``
    meanwhile. Raises TimeoutError if it isn't free within ``timeout`` seconds. A POSIX lock
    excludes nothing within this process, and closing it drops whatever lock this process holds
    on the file, so take it before this process's MIOpen has opened ``db``. MIOpen's exclusive
    lock is this POSIX lock and a hard-link lock beside it (``FSLockFile``), which this doesn't
    take: on a local filesystem the POSIX lock alone keeps MIOpen out, but on a shared one it
    may not reach other hosts, so :func:`seed_user_db` seeds only a db on a filesystem in
    :data:`LOCAL_FS`. A lock file or directory this creates is writable by all, as MIOpen makes
    them for other users' MIOpen; one that exists keeps its mode, and neither may be a symlink or
    another kind of file.

    Not covered: a process whose other threads already run MIOpen while this holds the lock (an
    application embedding M*'s engine after its own convs). The POSIX lock doesn't keep them out,
    the merge's rename can drop a record one writes meanwhile, and closing this lock's fd drops
    a lock one holds. A worker seeds before it builds a node (:func:`prepare_user_db`), when its
    MIOpen hasn't run yet; a caller that builds nodes itself and loads them into an engine seeds
    at the load, after their constructors, and must not run MIOpen on another thread then.
    Running the merge in a child process would cover that case too."""
    path = lock_path(db)
    made_dir = True
    try:
        path.parent.mkdir()
    except FileExistsError:
        made_dir = False
    # the lock dir by its fd from here, so a symlink swapped in for it is refused, not followed
    dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        if made_dir:
            with contextlib.suppress(OSError):
                os.fchmod(dir_fd, 0o777)
        fd, created = _open_file(path.name, os.O_RDWR, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    try:
        if created:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o777)
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{path} is still locked after {timeout:.0f} s") from e
                time.sleep(0.1)
        yield
    finally:
        os.close(fd)


class Merged(NamedTuple):
    added: int  # records appended to the user db
    total: int  # records in the tables, each key once


def _records(data: bytes) -> dict[bytes, bytes]:
    """A db's records by key: each key's first line, as MIOpen takes it, ending in a newline."""
    records: dict[bytes, bytes] = {}
    for line in data.splitlines(keepends=True):
        key, sep, _ = line.partition(b"=")
        if sep and key not in records:
            records[key] = line if line.endswith(b"\n") else line + b"\n"
    return records


def merge_missing(tables: Iterable[Path], user: Path) -> Merged:
    """Add to ``user`` the records of the gzipped ``tables`` whose key it lacks, under MIOpen's lock
    (:func:`miopen_lock`), so starts seeding at once add each record once; of tables with the same
    key, the first one's record. A key on any line of ``user`` counts as present, as MIOpen takes
    a key's first line, and what ``user`` holds is kept byte for byte. The merged file replaces
    ``user`` whole (:func:`_publish`), keeping its mode and group; one this creates is writable by
    all, as MIOpen makes it. MIOpen's ``<db>.time``, which makes a MIOpen that already read
    ``user`` read it again, is replaced the same way first: if either fails, ``user`` holds no
    record of the tables it didn't hold before, and the next start adds them. The temp files of a
    merge killed before its rename are deleted (:func:`_drop_leftovers`).

    Either file, if it exists, must be a regular file (else OSError) that this user owns and may
    write, with no ACL (else :class:`ForeignFileError`), checked before anything is written."""
    records: dict[bytes, bytes] = {}
    for table in tables:
        for key, line in _records(gzip.decompress(table.read_bytes())).items():
            records.setdefault(key, line)
    user.parent.mkdir(parents=True, exist_ok=True)
    with miopen_lock(user):
        added = _add_missing(records, user)
    return Merged(added, len(records))


def _add_missing(records: dict[bytes, bytes], user: Path) -> int:
    """:func:`merge_missing`'s merge of ``records`` into ``user``, under the db's lock, which the
    caller holds; the number of records ``user`` lacked."""
    _drop_leftovers(user)
    stamp = user.with_name(user.name + ".time")
    have, was = _read_file(user)
    stamp_was = _existing(stamp)
    present = _keys(have)
    add = b"".join(line for key, line in records.items() if key not in present)
    if add:
        _ours(user, was)
        _ours(stamp, stamp_was)
        if have and not have.endswith(b"\n"):
            add = b"\n" + add
        # RamDb's clock: steady_clock, which libstdc++ reads from CLOCK_MONOTONIC in ns
        _publish(stamp, str(time.monotonic_ns()).encode(), *_mode_and_group(stamp_was))
        _publish(user, have + add, *_mode_and_group(was))
    return len(records.keys() - present)


def _drop_leftovers(db: Path) -> None:
    """Delete the temp files that :func:`_publish` left beside ``db`` or its stamp
    (``.<name>.*.mstar``) when a merge was killed before its rename: only this user's regular
    files. Called under the db's lock, which every merge holds while its temp files exist, so
    each one there is a leftover."""
    prefix = f".{db.name}."
    with os.scandir(db.parent) as entries:
        names = [entry.name for entry in entries if entry.name.startswith(prefix) and entry.name.endswith(".mstar")]
    for name in names:
        with contextlib.suppress(OSError):
            st = os.lstat(db.parent / name)
            if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
                os.unlink(db.parent / name)


def default_user_db_dir() -> Path:
    """Where MIOpen keeps its user dbs with ``MIOPEN_USER_DB_PATH`` unset: ``~/.config/miopen``, as
    MIOpen expands ``~`` (:func:`_home`), and so where they were before M* had a dir of its own.
    Unless that is on a filesystem MIOpen counts as networked (:data:`MIOPEN_NETWORKED_FS`):
    there MIOpen takes the temp dir itself, a dir every user shares, which this doesn't name
    (:func:`miopen_user_db_dir` does)."""
    return Path(_home()) / ".config" / "miopen"


def miopen_user_db_dir() -> Path:
    """Where this process's MIOpen keeps its user dbs (``PrepareUserDbPath``):
    ``MIOPEN_USER_DB_PATH`` as is (:func:`user_db_dir`), else :func:`default_user_db_dir`, or the
    temp dir itself when that is on a filesystem in :data:`MIOPEN_NETWORKED_FS`."""
    if os.environ.get("MIOPEN_USER_DB_PATH"):
        return user_db_dir()
    default = default_user_db_dir()
    return _temp_dir() if _fs_type(default) in MIOPEN_NETWORKED_FS else default


def _named_owned_dir() -> Path | None:
    """The dir ``MIOPEN_USER_DB_PATH`` names if it is where :func:`owned_user_db_dir` puts M*'s,
    as it is unless the user set the variable; else None. Asks without making or logging
    anything, unlike that function."""
    named = user_db_dir()
    try:
        return named if named == _owned_path() else None
    except RuntimeError:   # no home
        return None


def take_over_default_dbs(name: str) -> None:
    """For a start whose MIOpen user db is in M*'s own dir (:func:`owned_user_db_dir`): copy into
    each of MIOpen's dbs ``name`` there (:data:`USER_DB_SUFFIXES`) that doesn't exist yet the
    records of the file of the same name in :func:`default_user_db_dir`, where MIOpen kept them
    before M* had a dir of its own. The first start after that change then reads the convs
    MIOpen had timed, and the tuning the user had saved, rather than timing them again; a db of
    M*'s that exists is left alone, so later starts take nothing over.

    Each copy is a merge into the missing db (:func:`_add_missing`) under its lock, and it reads
    the source under the source's lock, as a MIOpen of another program may be writing it. The
    source must be a regular file, not a symlink, that this user owns: what another user wrote
    is not taken in. A source refused so is said at INFO, as each start asks again (MIOpen
    writes a perf-db only when it tunes, so M*'s often never exists); another error, such as a
    lock held too long, is a warning. Both dirs must be on a local filesystem, where those locks
    keep MIOpen out (:func:`miopen_lock`); a home on a networked one, where MIOpen kept its dbs
    in the temp dir, gets nothing taken over. The source stays as it was. Logged, not raised."""
    if (owned := _named_owned_dir()) is None:
        return   # MIOPEN_USER_DB_PATH set by the user: MIOpen kept its dbs there before, too
    default = default_user_db_dir()
    if not (_on_local_fs(owned) and _on_local_fs(default)):
        return
    for suffix in USER_DB_SUFFIXES:
        source, user = default / f"{name}{suffix}", owned / f"{name}{suffix}"
        try:
            if _existing(user) is not None or _existing(source) is None:
                continue   # a later start, or nothing to take over
            with miopen_lock(user):
                if _existing(user) is not None:
                    continue   # another start took it over meanwhile
                with miopen_lock(source):
                    data, st = _read_file(source)
                if st is None:
                    continue
                if st.st_uid != os.getuid():
                    raise ForeignFileError(f"user {st.st_uid} owns {source}")
                copied = _add_missing(_records(data), user)
        except (ForeignFileError, NotRegularFileError) as e:
            logger.info("MIOpen: not taking over %s: %s", source, e)
        except OSError as e:
            logger.warning("MIOpen: could not take over %s into %s: %s", source, user, e)
        else:
            if copied:
                logger.info("MIOpen: took over the %d records of %s, where MIOpen kept them before, into %s",
                            copied, source, user)


def _mode_and_group(st: os.stat_result | None) -> tuple[int, int | None]:
    """What a replaced file keeps; a new one is writable by all, as MIOpen makes its files."""
    return (0o666, None) if st is None else (stat.S_IMODE(st.st_mode), st.st_gid)


def db_name(device: torch.device | int | None = None) -> str | None:
    """The name MIOpen gives its databases for ``device`` under the loaded MIOpen build
    (``gfx942130.HIP.3_5_1_dabb6df2b9``), MIOpen's device overrides included; None when the
    build string can't be read."""
    props = torch.cuda.get_device_properties(device)
    arch = os.environ.get("MIOPEN_DEVICE_ARCH") or props.gcnArchName
    try:
        cus = int(os.environ.get("MIOPEN_DEVICE_CU") or 0) or props.multi_processor_count
    except ValueError:
        cus = props.multi_processor_count
    version = miopen_db_version()
    return None if version is None else f"{db_basename(arch, cus)}.{version}"


def table_path(directory: Path, name: str) -> Path:
    """Where a kernel-table directory (:func:`mstar.kernels.table.table_dirs`) keeps the find table
    for MIOpen databases ``name``: ``<directory>/miopen/<name>.ufdb.txt.gz``."""
    return directory / TABLE_SUBDIR / f"{name}{TABLE_SUFFIX}"


def find_tables(name: str) -> list[Path]:
    """The find tables for MIOpen databases ``name``, one per kernel-table directory that has one,
    in :func:`mstar.kernels.table.table_dirs` order: ``MSTAR_KERNEL_TABLES``'s, then the package's."""
    return [path for directory in table_dirs() if (path := table_path(directory, name)).is_file()]


def untabled_first_start(device: torch.device | int | None = None) -> str | None:
    """For a start about to build its nodes: the name of ``device``'s MIOpen databases (or what
    stands for it when the build string can't be read) when no find table matches them
    (:func:`find_tables`) and MIOpen's user db for them doesn't exist yet (where MIOpen keeps it,
    :func:`miopen_user_db_dir`), a first start whose convs MIOpen's find will time
    (:func:`warn_untabled`); else None, as it is with the seeding off. Asked before any conv
    runs, which would make that db."""
    if not seeding_on():
        return None
    name = db_name(device)
    if name is not None and find_tables(name):
        return None
    if name is not None:
        with contextlib.suppress(OSError):
            if os.path.isfile(miopen_user_db_dir() / f"{name}.ufdb.txt"):
                return None   # a later start: MIOpen reads what its find recorded on the first
    return name or f"the MIOpen in {loaded_miopen()}"


def warn_untabled(name: str) -> None:
    """The warning for a first start (:func:`untabled_first_start`) whose nodes hold conv layers."""
    logger.warning(
        "MIOpen: no find table for %s, so on this first start MIOpen's find times the solvers of each conv "
        "problem, minutes for a model with many conv shapes; later starts read what it records. "
        "`python -m benchmark.kernels.miopen_table <model> --out DIR` makes a table for MSTAR_KERNEL_TABLES=DIR "
        "(docs/mintlify/cold-start.mdx)", name,
    )


def seed_user_db(device: torch.device | int | None = None) -> Merged | None:
    """Add the find tables for ``device`` and the loaded MIOpen build (:func:`find_tables`) to
    MIOpen's user find-db in the dir ``MIOPEN_USER_DB_PATH`` names (:func:`merge_missing`), which
    :func:`prepare_user_db` sets first. In M*'s dir, MIOpen's former dbs are taken over first
    (:func:`take_over_default_dbs`), with or without a table, so the tables add only what they
    lack. Logs what it added or why it added nothing, and returns the merge, or None. A table or
    db it can't read or write is logged, not raised: the start then runs MIOpen's find as it
    would without a table."""
    if not seeding_on():
        logger.info("MIOpen: %s=%s, so no find table is added", SEED_VAR, os.environ[SEED_VAR])
        return None
    has_dir = bool(os.environ.get("MIOPEN_USER_DB_PATH"))
    name = db_name(device)
    if name is None:
        logger.info("MIOpen: no build string found in %s, so no find table applies", loaded_miopen())
        return None
    version = name.partition(".")[2]
    if has_dir and version in LOCKED_IN_DB_DIR:
        take_over_default_dbs(name)
    tables = find_tables(name)
    if not tables:
        names = sorted({path.name.removesuffix(TABLE_SUFFIX) for directory in table_dirs()
                        for path in (directory / TABLE_SUBDIR).glob(f"*{TABLE_SUFFIX}")})
        logger.info("MIOpen: no find table for %s (tables: %s)", name, ", ".join(names) or "none")
        return None
    if version not in LOCKED_IN_DB_DIR:
        logger.warning(
            "MIOpen: not adding the %s find table: where MIOpen %s locks its db is not known here "
            "(mstar.kernels.miopen_db.LOCKED_IN_DB_DIR)", name, version,
        )
        return None
    if not has_dir:
        logger.warning(
            "MIOpen: no directory of M*'s own for its user db, so the %s find table is not added; set "
            "MIOPEN_USER_DB_PATH to a dir of yours on a local filesystem", name,
        )
        return None
    user: Path | str = "MIOpen's user db"
    try:
        user = user_db_dir() / f"{name}.ufdb.txt"
        if not _on_local_fs(user.parent):
            logger.info(
                "MIOpen: not adding the %s find table to %s: it is not on a local filesystem, where a POSIX "
                "lock may not keep out MIOpen on other hosts, which also lock with a hard link", name, user,
            )
            return None
        merged = merge_missing(tables, user)
    except ForeignFileError as e:
        logger.info("MIOpen: not adding the %s find table to %s: %s", name, user, e)
        return None
    except (OSError, EOFError, zlib.error) as e:
        logger.warning("MIOpen: could not add the %s find table to %s: %s", name, user, e)
        return None
    logger.info(
        "MIOpen: added %d of the %d records of %s to %s", merged.added, merged.total,
        ", ".join(map(str, tables)), user,
    )
    return merged


# the dbs this process prepared (prepare_user_db), by name
_prepared: set[str | None] = set()


def prepare_user_db(device: torch.device) -> str | None:
    """MIOpen's user db for a start on ``device``, once per process and db name: on a ROCm GPU,
    ``MIOPEN_USER_DB_PATH`` set to :func:`owned_user_db_dir` unless it holds a value already, then
    the find tables added (:func:`seed_user_db`). The only setter of that variable: MIOpen reads
    it once, at its first db access. Off ROCm it does nothing. Returns
    :func:`untabled_first_start`'s answer, asked after the seeding (which runs no conv), so a
    start that took over MIOpen's former db is not a first one, for :func:`warn_untabled_convs`
    once the nodes are built; None on a later call for the same db.

    ``EngineManager.build`` calls it before it builds a node, as a node's constructor may run
    convs (LTX's vae_compile). So does ``Engine.load_model``, for a caller that builds its nodes
    itself: after their constructors, then, but before the warmup's convs."""
    # a "cuda" device under a HIP build is a ROCm GPU; asked of the build, so that on NVIDIA and
    # CPU this makes no device call
    if torch.device(device).type != "cuda" or torch.version.hip is None:
        return None
    name = db_name(device)
    if name in _prepared:
        return None
    _prepared.add(name)
    if not os.environ.get("MIOPEN_USER_DB_PATH") and (owned := owned_user_db_dir()) is not None:
        os.environ["MIOPEN_USER_DB_PATH"] = str(owned)
    seed_user_db(device)
    return untabled_first_start(device)


def warn_untabled_convs(untabled: str | None, nodes: Iterable[torch.nn.Module]) -> None:
    """:func:`warn_untabled` for :func:`prepare_user_db`'s answer, if a built node holds a conv."""
    if untabled and any(isinstance(m, torch.nn.modules.conv._ConvNd) for node in nodes for m in node.modules()):
        warn_untabled(untabled)
