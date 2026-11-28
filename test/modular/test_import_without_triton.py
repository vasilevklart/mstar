"""``mstar.utils.triton_compat``: Triton's own modules where it is installed, and a
stand-in that defines kernels which raise only when launched where it is not."""
import sys

import pytest

from mstar.utils import triton_compat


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
