"""An alias of `mstar.utils.block_scaled_moe.trtllm_bmm`, the same module object."""
import sys

from mstar.utils.block_scaled_moe import trtllm_bmm

sys.modules[__name__] = trtllm_bmm
