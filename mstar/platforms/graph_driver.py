"""The driver calls that measure a captured graph's executable memory.

A graph's executable memory is outside any pool, so it is measured on
executables instantiated from the graph through the driver. CUDA's driver
(libcuda's ``cuGraph*``) and HIP's runtime (libamdhip64's ``hipGraph*``) take
the same arguments for these calls and return 0 for success.
"""

from __future__ import annotations

import ctypes


class GraphDriver:
    """The graph calls of driver library ``library``, whose names start with ``prefix``."""

    def __init__(self, library: str, prefix: str):
        self.library = library
        self.prefix = prefix

    def _call(self, name: str, *args) -> int:
        return getattr(ctypes.CDLL(self.library), self.prefix + name)(*args)

    def instantiate(self, graph) -> tuple[ctypes.c_void_p, int]:
        """An executable of ``graph``, a torch graph captured with ``keep_graph=True``, and the call's status."""
        executable = ctypes.c_void_p()
        status = self._call(
            "GraphInstantiateWithFlags",
            ctypes.byref(executable), ctypes.c_void_p(graph.raw_cuda_graph()), ctypes.c_ulonglong(0),
        )
        return executable, status

    def destroy(self, executable: ctypes.c_void_p) -> None:
        self._call("GraphExecDestroy", executable)

    def nodes(self, graph) -> int:
        """The nodes of ``graph``, captured with ``keep_graph=True`` so the driver still holds it."""
        count = ctypes.c_size_t(0)
        status = self._call("GraphGetNodes", ctypes.c_void_p(graph.raw_cuda_graph()), None, ctypes.byref(count))
        assert status == 0, f"{self.prefix}GraphGetNodes failed with status {status}"
        return count.value

    def __repr__(self) -> str:
        return f"GraphDriver({self.library!r}, {self.prefix!r})"


def loaded_library(name: str, maps: str = "/proc/self/maps") -> str:
    """The path of the copy of library ``name`` this process has loaded, else ``name``. A ROCm wheel of
    torch carries its own HIP runtime, and loading another one beside it by name would start a second."""
    try:
        with open(maps) as f:
            for line in f:
                path = line.split()[-1]
                if path.rsplit("/", 1)[-1].startswith(name):
                    return path
    except OSError:
        pass
    return name
