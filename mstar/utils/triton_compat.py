"""``triton`` and ``tl`` for modules that define Triton kernels, importable without Triton.

A kernel module imports them from here instead of from Triton. With Triton installed they are
Triton's own modules, so nothing changes. Without it (a CPU-only install, or a device Triton
has no backend for) the module still imports, and so does the engine above it:

- ``triton.jit``, ``triton.autotune`` and ``triton.heuristics`` give a kernel that raises
  ``TritonMissingError``, naming itself, when it is launched;
- ``triton.Config`` and every ``tl`` attribute are inert stand-ins, so decorators, annotations,
  constexpr defaults and dtype tables evaluate;
- ``triton.cdiv`` and ``triton.next_power_of_2`` compute, since host code sizes blocks with them;
- any other ``triton`` attribute raises ``TritonMissingError`` when it is used.

The stand-in is never put in ``sys.modules``, so torch and other packages still see no Triton.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NoReturn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ModuleNotFoundError as e:
    if e.name != "triton":  # Triton is there but broken: say so, as importing it directly would
        raise
    HAS_TRITON = False


class TritonMissingError(ModuleNotFoundError):
    """A Triton kernel, or a Triton call, was reached on an install without Triton."""

    def __init__(self, what: str):
        super().__init__(
            f"{what} needs Triton, which is not installed. Install the triton build that matches "
            "your torch, or choose a backend that does not use Triton kernels.",
            name="triton",
        )


class _MissingKernel:
    """A kernel defined without Triton. Launching it, or asking it for anything Triton's
    ``JITFunction`` has, raises; dunder lookups stay ``AttributeError`` so ``hasattr`` and
    ``inspect`` keep working."""

    def __init__(self, fn: Callable[..., Any]):
        self.fn = fn
        self.__name__ = fn.__name__
        self.__qualname__ = fn.__qualname__
        self.__module__ = fn.__module__
        self.__doc__ = fn.__doc__

    def _missing(self) -> NoReturn:
        raise TritonMissingError(f"Triton kernel {self.__module__}.{self.__qualname__}")

    def __getitem__(self, grid: Any) -> NoReturn:
        self._missing()

    def __call__(self, *args: Any, **kwargs: Any) -> NoReturn:
        self._missing()

    def __getattr__(self, name: str) -> NoReturn:
        if name.startswith("__"):
            raise AttributeError(name)
        self._missing()


def _as_kernel(fn: Any) -> _MissingKernel:
    return fn if isinstance(fn, _MissingKernel) else _MissingKernel(fn)


class _Inert:
    """A ``tl`` attribute without Triton: fine in an annotation, a default or a table, and
    ``tl.constexpr(v)`` is ``v``. Only a kernel body would compute with it, and none runs."""

    def __init__(self, name: str):
        self._name = name

    def __repr__(self) -> str:
        return f"<tl.{self._name}, without Triton>"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return args[0] if args else self


class _MissingLanguage:
    def __getattr__(self, name: str) -> _Inert:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Inert(name)


class _MissingTriton:
    language = _MissingLanguage()

    @staticmethod
    def jit(fn: Callable[..., Any] | None = None, **kwargs: Any) -> Any:
        return _as_kernel if fn is None else _as_kernel(fn)

    @staticmethod
    def autotune(*args: Any, **kwargs: Any) -> Callable[[Any], _MissingKernel]:
        return _as_kernel

    heuristics = autotune

    @staticmethod
    def Config(*args: Any, **kwargs: Any) -> None:
        return None

    @staticmethod
    def cdiv(x: int, div: int) -> int:
        return (x + div - 1) // div

    @staticmethod
    def next_power_of_2(n: int) -> int:
        # Triton's own bit trick, so 0 maps to 0 as it does there
        n -= 1
        for shift in (1, 2, 4, 8, 16, 32):
            n |= n >> shift
        return n + 1

    def __getattr__(self, name: str) -> NoReturn:
        if name.startswith("__"):
            raise AttributeError(name)
        raise TritonMissingError(f"triton.{name}")


if not HAS_TRITON:
    triton = _MissingTriton()
    tl = triton.language

__all__ = ["HAS_TRITON", "TritonMissingError", "tl", "triton"]
