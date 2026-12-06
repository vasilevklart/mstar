"""The vocoder's frame buckets, for the S3Gen node's regions.

The flow-matching estimator is 56 small transformer blocks of width 256 over
a few hundred mel frames. One Euler step launches several hundred kernels of
a few microseconds each, so a solve (10 steps, guidance doubling the rows)
is bound by kernel launches rather than by arithmetic, whatever the batch;
the conformer encoder in front of it and the HiFT vocoder behind it have the
same profile at chunk sizes. Each stage replays the S3Gen node's piecewise
regions (``S3GenSubmodule.get_piecewise_accelerator_graph_configs``), which
the engine's capture plan sizes and captures beside every other graph. The
vocoder's buckets are ``vocoder_bucket``'s.
"""

from __future__ import annotations


def vocoder_frame_step(step: int) -> int:
    """``step`` as the vocoder's frame bucket (``s3gen_vocoder_frame_bucket``):
    a power of two."""
    if step < 1 or step & (step - 1):
        raise ValueError(f"the vocoder's frame bucket {step} must be a power of two")
    return int(step)


def vocoder_bucket(frames: int, step: int) -> int:
    """The padded frame count a ``frames``-frame vocoder call replays at: the
    next multiple of ``step``."""
    return -(-frames // step) * step
