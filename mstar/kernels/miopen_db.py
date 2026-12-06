"""MIOpen's find results shipped per chip and MIOpen build, and the seeding of MIOpen's user
find-db from them. What a start gets from this, and how to turn it off, is in
docs/mintlify/cold-start.mdx (compile-cache).

On ROCm torch runs every convolution through MIOpen's find, which picks a solver for each new
conv problem by timing the ones that apply, and keeps the timings in its user find-db
(``*.ufdb.txt``, one ``key=value`` record per conv problem). A find that has the problem's
record takes its fastest solver and times nothing, in a new process too: it builds only that
solver's kernel.

MIOpen names the file for the device and its own build (:func:`db_basename`,
:func:`miopen_db_version`), as ``gfx942130.HIP.3_5_1_dabb6df2b9.ufdb.txt`` for a gfx942 with
0x130 = 304 CUs under the MIOpen in torch 2.12.1's ROCm 7.2 wheel, and reads only the file named
for itself. ``tables/miopen/`` holds such files, gzipped: the find-db that cold starts wrote on
the chip each is named for (``python -m benchmark.kernels.miopen_table`` makes one). They hold
no perf-db (``*.udb.txt``, the solvers' parameters that MIOpen's exhaustive search tunes): on an
MI300X that search takes hours for Kokoro's convs.

:func:`seed_user_db` adds a table's records to MIOpen's user find-db, only for the problems it
lacks: a record MIOpen wrote is never replaced. Unless ``MIOPEN_USER_DB_PATH`` says otherwise
that db is in a directory M* owns (:func:`owned_user_db_dir`), not the ``~/.config/miopen``
every MIOpen program under the home reads.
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
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import torch

from mstar.utils.cache_home import user_cache_dir

logger = logging.getLogger(__name__)

TABLE_DIR = Path(__file__).parent / "tables" / "miopen"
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
# statfs f_type of the filesystems MIOpen counts as networked (expanduser.cpp): NFS, SMB, SMB2,
# CIFS, Coda, OCFS2, AFS, Lustre, Ceph
NETWORK_FS = {0x6969, 0x517B, 0xFE534D42, 0xFF534D42, 0x73757245, 0x7461636F, 0x5346414F, 0x0BD00BD0, 0x00C36400}
LOCK_TIMEOUT_S = 60.0  # as long as MIOpen waits for a db lock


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


def _on_network_fs(path: Path) -> bool:
    """Whether ``path``, or its nearest existing parent, is on a filesystem MIOpen counts as
    networked (``IsNetworkedFilesystem``); False when statfs fails, as MIOpen decides."""
    return _fs_type(path) in NETWORK_FS


def seeding_on() -> bool:
    """Whether :data:`SEED_VAR` leaves the seeding on (the default)."""
    return os.environ.get(SEED_VAR, "").strip().lower() not in ("0", "false", "no", "off")


# (dir, why) refusals logged by this process: the conductor, each worker's env defaults and its
# seeding all ask for the dir
_refusals: set[tuple[str, str]] = set()


def _refuse(path: Path, why: str) -> None:
    if (str(path), why) not in _refusals:
        _refusals.add((str(path), why))
        logger.warning("MIOpen: not using %s for its user db: %s", path, why)


def _private_dir(path: Path) -> Path | None:
    """``path``, made if missing, as a directory only this user can enter: kept only if it is a
    directory, not a symlink, that this user owns, and set to 0700 if its mode is any other, as
    MIOpen opens the files it writes there to every user. Logs why it refuses one, once."""
    with contextlib.suppress(FileExistsError):
        path.mkdir(mode=0o700)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as e:   # ENOTDIR for a symlink too, with O_DIRECTORY
        why = e.strerror
        with contextlib.suppress(OSError):
            mode = os.lstat(path).st_mode
            why = "it is a symlink" if stat.S_ISLNK(mode) else why if stat.S_ISDIR(mode) else "it is not a directory"
        _refuse(path, f"{why}; MIOPEN_USER_DB_PATH names another")
        return None
    try:
        st = os.fstat(fd)
        if st.st_uid != os.getuid():
            _refuse(path, f"user {st.st_uid} owns it, not this one")
            return None
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    return path


def owned_user_db_dir() -> Path | None:
    """The directory M* gives MIOpen for its user databases when ``MIOPEN_USER_DB_PATH`` is unset:
    ``$XDG_CACHE_HOME/mstar/miopen``, beside the Inductor cache, so what it seeds stays out of
    MIOpen's default ``~/.config/miopen``. Where that is on a network filesystem it is
    ``<temp dir>/mstar-miopen-<uid>``, as MIOpen keeps its own db off one so that a cluster's
    nodes don't share it. Either is this user's alone (:func:`_private_dir`); None when seeding
    is off or it isn't, or can't be made, writable."""
    if not seeding_on():
        return None
    try:
        path = user_cache_dir() / "mstar" / "miopen"
        if _on_network_fs(path):
            path = _temp_dir() / f"mstar-miopen-{os.getuid()}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path = _private_dir(path)
    except (OSError, RuntimeError):
        return None
    return path if path is not None and os.access(path, os.W_OK) else None


def user_db_env() -> dict[str, str | Callable[[str | None], str]]:
    """``RocmPlatform.process_env_defaults``'s part: ``MIOPEN_USER_DB_PATH`` set to
    :func:`owned_user_db_dir` unless it holds a value already, which MIOpen reads once, at its
    first db access. Nothing when seeding is off."""
    if os.environ.get("MIOPEN_USER_DB_PATH") or (owned := owned_user_db_dir()) is None:
        return {}
    return {"MIOPEN_USER_DB_PATH": lambda current: current or str(owned)}


def user_db_dir() -> Path:
    """The directory ``MIOPEN_USER_DB_PATH`` names, with ``~`` expanded as MIOpen does
    (``PrepareUserDbPath``, which uses the value as it is)."""
    return Path(os.environ["MIOPEN_USER_DB_PATH"].replace("~", _home()))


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
        fd = os.open(path, flags, dir_fd=dir_fd)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    return fd, False


def _read_file(path: Path) -> tuple[bytes, int | None]:
    """``path``'s bytes and mode, or no bytes and None if it doesn't exist. Refuses a symlink or
    anything but a regular file (OSError)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    except FileNotFoundError:
        return b"", None
    with open(fd, "rb") as f:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        return f.read(), stat.S_IMODE(st.st_mode)


def _publish(path: Path, data: bytes, mode: int) -> None:
    """Write ``data`` to a new file beside ``path`` and rename it over ``path``, as MIOpen rewrites
    a db: a reader sees the old file or the new one, a write cut short (a full disk) leaves
    ``path`` as it was, and a symlink at ``path`` is replaced, not followed. The file gets
    ``mode``."""
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".mstar")
    try:
        with open(fd, "wb") as f:
            f.write(data)
            f.flush()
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
    take: on a local filesystem the POSIX lock alone keeps MIOpen out, but on a network one it
    may not reach other hosts, so :func:`seed_user_db` seeds no db on a filesystem MIOpen counts
    as networked. On one it doesn't (a FUSE mount, say) whose POSIX locks don't reach other
    hosts, the worst case is a record that a MIOpen there writes meanwhile being lost: the db is
    replaced whole (:func:`merge_missing`), never left half written. A lock file or directory
    this creates is writable by all, as MIOpen makes them for other users' MIOpen; one that
    exists keeps its mode, and neither may be a symlink."""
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
    total: int  # records in the table


def merge_missing(table: Path, user: Path) -> Merged:
    """Add to ``user`` the records of the gzipped ``table`` whose key it lacks, under MIOpen's lock
    (:func:`miopen_lock`), so starts seeding at once add each record once. A key on any line of
    ``user`` counts as present, as MIOpen takes a key's first line, and what ``user`` holds is
    kept byte for byte. The merged file replaces ``user`` whole (:func:`_publish`), keeping its
    mode; one this creates is writable by all, as MIOpen makes it. MIOpen's ``<db>.time``, which
    makes a MIOpen that already read ``user`` read it again, is replaced the same way first: if
    either fails, ``user`` holds no record of the table it didn't hold before, and the next start
    adds them."""
    records: dict[bytes, bytes] = {}
    for line in gzip.decompress(table.read_bytes()).splitlines(keepends=True):
        key, sep, _ = line.partition(b"=")
        if sep and key not in records:
            records[key] = line if line.endswith(b"\n") else line + b"\n"
    user.parent.mkdir(parents=True, exist_ok=True)
    stamp = user.with_name(user.name + ".time")
    with miopen_lock(user):
        have, mode = _read_file(user)
        present = _keys(have)
        add = b"".join(line for key, line in records.items() if key not in present)
        if add:
            if have and not have.endswith(b"\n"):
                add = b"\n" + add
            # RamDb's clock: steady_clock, which libstdc++ reads from CLOCK_MONOTONIC in ns
            try:
                was = os.lstat(stamp)
                stamp_mode = stat.S_IMODE(was.st_mode) if stat.S_ISREG(was.st_mode) else 0o666
            except FileNotFoundError:
                stamp_mode = 0o666
            _publish(stamp, str(time.monotonic_ns()).encode(), stamp_mode)
            _publish(user, have + add, 0o666 if mode is None else mode)
    return Merged(len(records.keys() - present), len(records))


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


def untabled_first_start(device: torch.device | int | None = None, table_dir: Path = TABLE_DIR) -> str | None:
    """For a start about to build its nodes: the name of ``device``'s MIOpen databases (or what
    stands for it when the build string can't be read) when no shipped table matches them and
    MIOpen's user db for them doesn't exist yet, a first start whose convs MIOpen's find will time
    (:func:`warn_untabled`); else None, as it is with the seeding off. Asked before any conv
    runs, which would make that db."""
    if not seeding_on():
        return None
    name = db_name(device)
    if name is not None and (table_dir / f"{name}{TABLE_SUFFIX}").is_file():
        return None
    if name is not None and os.environ.get("MIOPEN_USER_DB_PATH"):
        with contextlib.suppress(OSError):
            if os.path.isfile(user_db_dir() / f"{name}.ufdb.txt"):
                return None   # a later start: MIOpen reads what its find recorded on the first
    return name or f"the MIOpen in {loaded_miopen()}"


def warn_untabled(name: str) -> None:
    """The warning for a first start (:func:`untabled_first_start`) whose nodes hold conv layers."""
    logger.warning(
        "MIOpen: no shipped find table for %s, so on this first start MIOpen's find times the solvers of each "
        "conv problem, minutes for a model with many conv shapes; later starts read what it records. "
        "`python -m benchmark.kernels.miopen_table <model>` makes a table (docs/mintlify/cold-start.mdx)", name,
    )


def seed_user_db(device: torch.device | int | None = None, table_dir: Path = TABLE_DIR) -> Merged | None:
    """Add the shipped table for ``device`` and the loaded MIOpen build to MIOpen's user find-db
    (:func:`merge_missing`), in :func:`owned_user_db_dir` when ``MIOPEN_USER_DB_PATH`` is unset
    (and then set it, for this process's MIOpen, which reads it at its first conv). Logs what it
    added or why it added nothing, and returns the merge, or None. A table or db
    it can't read or write is logged, not raised: the start then runs MIOpen's find as it would
    without a table."""
    if not seeding_on():
        logger.info("MIOpen: %s=%s, so no shipped find table is added", SEED_VAR, os.environ[SEED_VAR])
        return None
    name = db_name(device)
    if name is None:
        logger.info("MIOpen: no build string found in %s, so no shipped find table applies", loaded_miopen())
        return None
    table = table_dir / f"{name}{TABLE_SUFFIX}"
    if not table.is_file():
        shipped = sorted(path.name.removesuffix(TABLE_SUFFIX) for path in table_dir.glob(f"*{TABLE_SUFFIX}"))
        logger.info("MIOpen: no shipped find table for %s (shipped: %s)", name, ", ".join(shipped) or "none")
        return None
    version = name.partition(".")[2]
    if version not in LOCKED_IN_DB_DIR:
        logger.warning(
            "MIOpen: not adding the shipped %s table: where MIOpen %s locks its db is not known here "
            "(mstar.kernels.miopen_db.LOCKED_IN_DB_DIR)", name, version,
        )
        return None
    if not os.environ.get("MIOPEN_USER_DB_PATH"):
        owned = owned_user_db_dir()
        if owned is None:
            logger.warning(
                "MIOpen: no writable directory of M*'s own for its user db, so the shipped %s table is not "
                "added; set MIOPEN_USER_DB_PATH to one", name,
            )
            return None
        # a worker has it from RocmPlatform.process_env_defaults already; this is for an engine
        # built outside one, before its MIOpen first reads the variable
        os.environ["MIOPEN_USER_DB_PATH"] = str(owned)
    user: Path | str = "MIOpen's user db"
    try:
        user = user_db_dir() / f"{name}.ufdb.txt"
        if _on_network_fs(user.parent):
            logger.info(
                "MIOpen: not adding the shipped %s table to %s: it is on a network filesystem, where a POSIX "
                "lock may not keep out MIOpen on other hosts, which also lock with a hard link", name, user,
            )
            return None
        merged = merge_missing(table, user)
    except (OSError, EOFError, zlib.error) as e:
        logger.warning("MIOpen: could not add the shipped %s table to %s: %s", name, user, e)
        return None
    logger.info(
        "MIOpen: added %d of the %d records of the shipped %s table to %s", merged.added, merged.total, name, user,
    )
    return merged
