"""Without Triton, the CLI, the engine, the model registry and the serve path still
import, a resource's CPU path still runs, and a Triton kernel raises naming itself
only when it is launched (``mstar.utils.triton_compat``).

The import checks run in a subprocess with ``triton`` blocked on the meta path:
this process has the conftest's stand-in for it, and CI installs the real one.
"""
import subprocess
import sys

import pytest

from mstar.utils import triton_compat

_NO_TRITON = """\
import sys

class _NoTriton:
    def find_spec(self, name, path=None, target=None):
        if name == "triton" or name.startswith("triton."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _NoTriton())
"""

# what `mstar serve` imports on its way to a worker's forward, one model whose package has
# no Triton kernels of its own, and resources a model builds as it loads, which their specs
# import only then: the sampler, ragged (encoder) attention and the KV pool's resident tables
_SERVE_PATH = (
    "mstar.cli.main",
    "mstar.api_server.entrypoint",
    "mstar.conductor.conductor",
    "mstar.worker.worker",
    "mstar.engine.engine",
    "mstar.model.registry",
    "mstar.model.qwen3_asr.qwen3_asr_model",
    "mstar.engine.resources.sampler.resource",
    "mstar.engine.resources.attn.ragged.base",
    "mstar.engine.resources.kv.resident",
)


def _run_without_triton(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _NO_TRITON + code],
        capture_output=True, text=True, timeout=300, check=False,
    )


def test_the_serve_path_imports_without_triton():
    imports = "".join(f"import {module}\n" for module in _SERVE_PATH)
    result = _run_without_triton(
        imports
        + "from mstar.utils.triton_compat import HAS_TRITON\n"
        + "print(HAS_TRITON, 'triton' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr[-3000:]
    # and the stand-in stays out of sys.modules, where torch would take it for Triton
    assert result.stdout.split()[-2:] == ["False", "False"]


def test_a_kernel_raises_naming_itself_only_when_launched_without_triton():
    result = _run_without_triton(
        "import torch\n"
        "from mstar.engine.resources import resident\n"
        "from mstar.utils.triton_compat import TritonMissingError\n"
        "store = torch.zeros(4, dtype=torch.int64)\n"
        "resident.scatter_cells(store, torch.tensor([[1, 3], [5, 7]]))\n"
        "print(store.tolist())\n"
        "try:\n"
        "    resident._scatter_cells_kernel[(1,)](store, store, store)\n"
        "except TritonMissingError as e:\n"
        "    print(e.name, '|', e)\n"
    )
    assert result.returncode == 0, result.stderr[-3000:]
    cpu_path, error = result.stdout.strip().splitlines()[-2:]
    assert cpu_path == "[0, 5, 0, 7]", "the CPU path of a resource needs no Triton"
    assert error.startswith("triton | Triton kernel mstar.engine.resources.resident._scatter_cells_kernel needs Triton")


def test_with_triton_installed_the_names_are_its_own_modules():
    # here the conftest's stand-in is installed as `triton`, as the real one is on a GPU host
    assert triton_compat.HAS_TRITON
    assert triton_compat.triton is sys.modules["triton"]
    assert triton_compat.tl is sys.modules["triton.language"]


def test_the_stand_in_defines_kernels_and_sizes_blocks_as_triton_does():
    triton = triton_compat._MissingTriton()
    tl = triton.language

    @triton.autotune(configs=[triton.Config({"BLOCK": 64}, num_warps=4)], key=["n"])
    @triton.jit(do_not_specialize=["n"])
    def kernel(x_ptr, n, BLOCK: tl.constexpr = tl.constexpr(64)):
        tl.store(x_ptr, tl.load(x_ptr))

    assert kernel.__name__ == "kernel" and not hasattr(kernel, "__wrapped__")
    with pytest.raises(triton_compat.TritonMissingError, match="Triton kernel .*kernel needs Triton"):
        kernel[(1,)](None, 1)
    with pytest.raises(triton_compat.TritonMissingError, match="Triton kernel"):
        kernel.run(None, 1, grid=(1,), warmup=False)
    with pytest.raises(triton_compat.TritonMissingError, match=r"triton\.runtime needs Triton"):
        triton.runtime  # noqa: B018
    assert [triton.cdiv(n, 16) for n in (0, 1, 16, 17)] == [0, 1, 1, 2]
    assert triton.next_power_of_2(0) == 0
    assert all(triton.next_power_of_2(n) == 1 << (n - 1).bit_length() for n in range(1, 5000))
