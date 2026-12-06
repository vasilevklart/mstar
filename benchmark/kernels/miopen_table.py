#!/usr/bin/env python3
"""Make the MIOpen find table for this GPU and torch's MIOpen build, from a cold start of each
model given, on one idle GPU of the kind the table is for.

    python -m benchmark.kernels.miopen_table kokoro --out ~/kernel-tables

Each model starts once with ``mstar serve`` on an empty MIOpen user db, with seeding off
(``MSTAR_MIOPEN_SEED=0``) so no table goes into it, and stops once ``/health`` answers; they
start one after another into the same db, so it ends up with MIOpen's find results for every
conv problem their starts met (their capture sizing and warm-up). The table is that db, its
records sorted by problem and gzipped, over the records an existing table there holds unless
``--fresh``. ``--out DIR`` writes ``DIR/miopen/<db name>.ufdb.txt.gz`` for a server to read with
``MSTAR_KERNEL_TABLES=DIR``; ``--write`` writes into the package's tables, to commit. A table
seeds only on a MIOpen build listed in ``mstar.kernels.miopen_db.LOCKED_IN_DB_DIR``; for a new
build, check where it locks its db and list it there.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from mstar.kernels.miopen_db import LOCKED_IN_DB_DIR, SEED_VAR, db_name, table_path
from mstar.kernels.table import TABLE_DIR


def read_records(data: bytes) -> dict[bytes, bytes]:
    """A find-db's records by problem key, each line ending in a newline; a key's last record wins."""
    records = {}
    for line in data.splitlines():
        key, sep, _ = line.partition(b"=")
        if sep:
            records[key] = line + b"\n"
    return records


def table_bytes(records: dict[bytes, bytes]) -> bytes:
    """The gzipped table: records sorted by key, and no timestamp, so equal records give equal bytes."""
    return gzip.compress(b"".join(records[key] for key in sorted(records)), compresslevel=9, mtime=0)


def cold_start(model: str, db: Path, port: int, timeout_s: float, serve_args: list[str]) -> float:
    """Serve ``model`` with MIOpen's user db in ``db`` and seeding off until ``/health`` answers,
    then stop it; returns the seconds to healthy. Raises if it exits or times out first, or if
    something else listens on ``port`` (its ``/health`` would end the start early)."""
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # as the server binds
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as e:
            raise SystemExit(f"port {port} is taken ({e}); pass --port") from e
    env = {**os.environ, "MIOPEN_USER_DB_PATH": str(db), SEED_VAR: "0"}
    cmd = [sys.executable, "-m", "mstar.cli.main", "serve", model, "--host", "127.0.0.1", "--port", str(port),
           *serve_args]
    print(f"{model}: {shlex.join(cmd)}", flush=True)
    t0 = time.monotonic()
    server = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        while time.monotonic() - t0 < timeout_s:
            if server.poll() is not None:
                raise RuntimeError(f"{model}: the server exited with {server.returncode} before it was healthy")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                    if response.status == 200:
                        return time.monotonic() - t0
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(3)
        raise TimeoutError(f"{model}: not healthy after {timeout_s:.0f} s")
    finally:
        stop(server)


def stop(server: subprocess.Popen) -> None:
    """Stop the server and its workers, one process group: SIGINT, then SIGKILL to what is left
    after a minute."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGINT)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        server.poll()
        try:
            os.killpg(server.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(1)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGKILL)
    server.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="what `mstar serve` takes: a model key or a deployment YAML")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", type=Path, help="write DIR/miopen/<db name>.ufdb.txt.gz (for MSTAR_KERNEL_TABLES)")
    where.add_argument("--write", action="store_true", help=f"write into {TABLE_DIR}")
    parser.add_argument("--fresh", action="store_true", help="drop the records an existing table holds")
    parser.add_argument("--db", type=Path, help="an empty directory for the user db, kept (default: a temp dir)")
    parser.add_argument("--serve-args", default="", help="more `mstar serve` arguments, as one string")
    parser.add_argument("--port", type=int, default=18977)
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds each start may take to get healthy")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="miopen-table-") as scratch:
        db = args.db or Path(scratch)
        db.mkdir(parents=True, exist_ok=True)
        # a find-db would skip problems, and a tuned perf-db (*.udb.txt) would change the timings
        if any(db.iterdir()):
            sys.exit(f"{db} is not empty; the table must come from cold starts on an empty MIOpen db")
        for model in args.models:
            took = cold_start(model, db, args.port, args.timeout, shlex.split(args.serve_args))
            print(f"{model}: healthy in {took:.0f} s", flush=True)

        # this process's first device call, after the servers are gone
        name = db_name(0)
        if name is None:
            sys.exit("no MIOpen build string found in the loaded libMIOpen")
        found = db / f"{name}.ufdb.txt"
        if not found.is_file():
            sys.exit(f"the starts wrote no {found.name} (in {db}: {sorted(p.name for p in db.iterdir())})")
        records = read_records(found.read_bytes())

    table = table_path(TABLE_DIR if args.write else args.out, name)
    kept = {} if args.fresh or not table.is_file() else read_records(gzip.decompress(table.read_bytes()))
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_bytes(table_bytes({**kept, **records}))
    print(f"{table}: {len(records)} records from the starts, {len(kept.keys() - records.keys())} kept from before")
    version = name.partition(".")[2]
    if version not in LOCKED_IN_DB_DIR:
        print(f"MIOpen {version} is not in mstar.kernels.miopen_db.LOCKED_IN_DB_DIR, so no start seeds from this "
              "table until it is checked and listed there", file=sys.stderr)


if __name__ == "__main__":
    main()
