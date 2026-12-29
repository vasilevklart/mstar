"""An alias of `mstar.utils.block_scaled_moe.experts`, the same module object."""
import sys

from mstar.utils.block_scaled_moe import experts

sys.modules[__name__] = experts
