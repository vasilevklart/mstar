"""The GPU runtime library torch itself loaded, found by its mapping rather than by name."""

from __future__ import annotations


def mapped_library(stem: str, maps: str = "/proc/self/maps") -> str:
    """The path of the one copy of library ``stem`` (``libamdhip64``, ``libcudart``) this process maps.

    A ROCm or CUDA wheel of torch carries its own runtime, and loading one by name could load another
    toolkit's beside it, which knows none of torch's streams or graphs. Raises OSError unless exactly one
    copy is mapped, and it still exists on disk to load.
    """
    with open(maps) as f:
        paths = {line.split(maxsplit=5)[5].rstrip("\n") for line in f if f"/{stem}.so" in line}
    if len(paths) != 1 or next(iter(paths)).endswith(" (deleted)"):
        raise OSError(f"expected one {stem} mapped by torch, found {sorted(paths)}")
    return paths.pop()
