"""Qwen3.5's interleaved 3D MRoPE, over a partial rotary dim.

Model-side because the position resource serves only 1D RoPE. The three grids
are interleaved ``[T,H,W,T,H,W,...]`` over the frequency dims, and only
``head_dim * partial_rotary_factor`` of each head is rotated (64 of 256 for
every released size).

The position and table helpers live in ``model/components/mrope.py``, shared with
the scaffold's Qwen3-VL prompt encoder. The partial rotation stays here, and so do
the plain text tables, which only Qwen3.5's in-graph steps read.

TODO: ``qwen3_omni/components/rope.py`` still duplicates them.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from mstar.model.components.mrope import compute_3d_cos_sin, compute_inv_freq  # noqa: F401


def compute_text_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    target_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin of shape ``[seq_len, rotary_dim]`` for text rows, from their 1D ``[seq_len]`` positions.

    A text row's three grids are one position, so every frequency dim turns by ``pos * inv_freq[i]``
    whichever grid the interleave assigns it: the same tables as `compute_3d_cos_sin` over the positions
    expanded to three rows, without weaving them. A captured decode step uses this, as do captured text
    prefill and mixed steps under ``ingraph_decode_rope``: Inductor fuses the weave into one kernel, which
    Triton 3.7.1 miscompiles under some tuned launch configs (measured on that kernel alone). Before this, a
    decode step's graph held such a kernel, though none was seen failing.
    """
    freqs = positions[:, None].float() * inv_freq[None, :].float()  # [seq_len, rotary_dim // 2]
    # doubled for the rotate-half convention
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    if target_dtype is not None:
        cos, sin = cos.to(target_dtype), sin.to(target_dtype)
    return cos, sin


def _rotate_partial(x: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    """rotate_half over the leading ``rotary_dim`` dims, zeros over the rest."""
    half = rotary_dim // 2
    return torch.cat(
        (-x[..., half:rotary_dim], x[..., :half], torch.zeros_like(x[..., rotary_dim:])),
        dim=-1,
    )


def apply_partial_mrope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the leading ``cos.shape[-1]`` dims of each head, pass the rest.

    ``q``/``k`` are ``[tokens, heads, head_dim]``; cos/sin are
    ``[tokens, rotary_dim]`` and broadcast over the head axis.

    Written over the whole head (cos 1 and sin 0 past the rotary dims, which
    leaves those dims exact) rather than as a rotated slice concatenated with
    the rest, so inductor emits one kernel per tensor, fused with the q/k norm,
    instead of one per slice.
    """
    rotary_dim = cos.shape[-1]
    extra = q.shape[-1] - rotary_dim
    cos = F.pad(cos, (0, extra), value=1.0).unsqueeze(unsqueeze_dim)
    sin = F.pad(sin, (0, extra), value=0.0).unsqueeze(unsqueeze_dim)
    return (
        q * cos + _rotate_partial(q, rotary_dim) * sin,
        k * cos + _rotate_partial(k, rotary_dim) * sin,
    )
