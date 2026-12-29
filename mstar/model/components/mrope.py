"""3D MRoPE for prompts with media: the 3D positions, from an intake layout or per image,
a packed step's, and the rotary tables they give, in two layouts.

Text advances all three grids together; an image holds T and sweeps H and W over its
merged patch grid, and moves the cursor by ``max(h', w')``. Both layouts below take these
positions, and ``mrope_section`` counts the frequency dims each grid gets.

* Qwen's (Qwen3-VL, Qwen3.5, Qwen3-Omni's Thinker, the Cosmos3 reasoner;
  ``recompose_frequencies``): dims are interleaved ``[T, H, W, T, H, W, ...]`` with T taking
  the tail, and a dim's pair is split across the halves of the head (rotate-half).
* GLM-5.4's (``glm_mrope_axes``): dims cycle through the grids and skip one whose section is
  used up, so H and W share the tail, and a dim's pair is adjacent (``x[2i], x[2i + 1]``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mstar.model.submodule_base import ARNodeInputs


def mrope_position_ids(pos_ids: torch.Tensor | None, inputs: list[ARNodeInputs]) -> torch.Tensor:
    """``[3, total_tokens]`` for the step, in packed request order.

    A pure-text step is ``pos_ids``, the position resource's planned 1D
    positions, broadcast across the three grids (a view, no copy). An image's
    grids do not advance together, so a request with `custom_pos_ids` supplies
    its own and the step concatenates, using the slice of ``pos_ids`` for text.
    """
    text_rows = [inp.custom_pos_ids is None for inp in inputs]
    assert pos_ids is not None or not any(text_rows), (
        "position resource has no plan for this step; `plan` must run before `preprocess`"
    )
    if all(text_rows):
        return pos_ids[:sum(inp.input_seq_len for inp in inputs)].unsqueeze(0).expand(3, -1)

    parts: list[torch.Tensor] = []
    offset = 0
    for inp in inputs:
        span = inp.input_seq_len
        if inp.custom_pos_ids is not None:
            parts.append(inp.custom_pos_ids.float())
        else:
            parts.append(pos_ids[offset:offset + span].float().unsqueeze(0).expand(3, -1))
        offset += span
    return torch.cat(parts, dim=1)


def layout_position_ids(
    layout: dict, merge_size: int, num_tokens: int, start: int = 0, device: torch.device | None = None,
) -> tuple[torch.Tensor, int]:
    """``[3, num_tokens]`` MRoPE ids of a prompt whose media runs ``layout``
    places (``offset``, ``tokens`` and a ``(t, h, w)`` patch ``grid`` per run),
    counted from ``start``, and how far the prompt moves the position cursor.

    Text takes one position a token on all three axes. A media run spans
    ``max(h', w')`` positions (``h' = h // merge_size``) but ``t * h' * w'``
    tokens: T is constant across a frame while H and W sweep the merged grid,
    row-major, all based at the cursor. Built on ``device`` from host values.
    """
    pieces: list[torch.Tensor] = []
    pos, cursor = start, 0

    def axis(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.float, device=device) + pos

    for offset, tokens, (t, h, w) in zip(
        layout.get("offset", ()), layout.get("tokens", ()), layout.get("grid", ()), strict=True,
    ):
        if offset > cursor:
            pieces.append(axis(offset - cursor).expand(3, -1))
            pos += offset - cursor
        h, w = h // merge_size, w // merge_size
        pieces.append(torch.stack(torch.meshgrid(axis(t), axis(h), axis(w), indexing="ij")).reshape(3, -1))
        pos += max(h, w)
        cursor = offset + tokens
    if num_tokens > cursor:
        pieces.append(axis(num_tokens - cursor).expand(3, -1))
        pos += num_tokens - cursor
    return torch.cat(pieces, dim=1), pos - start


def layout_extent(layout: dict, merge_size: int, length: int) -> int:
    """How far a prompt of ``length`` tokens whose media runs ``layout`` places
    moves the position cursor (``layout_position_ids``' advance), for its KV
    span."""
    return length + sum(
        max(h, w) // merge_size - tokens
        for tokens, (_, h, w) in zip(layout.get("tokens", ()), layout.get("grid", ()), strict=True)
    )


def compute_inv_freq(
    rotary_dim: int, rope_theta: float, device: torch.device | None = None,
) -> torch.Tensor:
    """``1 / theta^(2i/d)`` over the rotated dims only; ``[rotary_dim // 2]``."""
    return 1.0 / (
        rope_theta
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.int64, device=device).float()
            / rotary_dim
        )
    )


def recompose_frequencies(
    freqs: torch.Tensor, mrope_section: list[int],
) -> torch.Tensor:
    """Weave the three grids together, T as the base and H/W overwriting.

    ``freqs`` is ``[3, seq_len, rotary_dim // 2]``; T keeps dims 0,3,6..., H
    takes 1,4,7..., W 2,5,8... (the ``mrope_interleaved`` layout).
    """
    out = freqs[0].clone()
    for dim, offset in enumerate((1, 2), start=1):  # H, W
        idx = slice(offset, mrope_section[dim] * 3, 3)
        out[..., idx] = freqs[dim, ..., idx]
    return out


def compute_3d_cos_sin(
    position_ids_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: list[int],
    target_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin of shape ``[seq_len, rotary_dim]`` from ``[3, seq_len]`` positions."""
    pos = position_ids_3d[:, None, :].float()        # [3, 1, seq_len]
    ifreq = inv_freq[None, :, None].float()          # [1, rotary_dim//2, 1]
    freqs = (ifreq * pos).transpose(1, 2)            # [3, seq_len, rotary_dim//2]
    freqs = recompose_frequencies(freqs, mrope_section)
    # doubled for the rotate-half convention
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    if target_dtype is not None:
        cos, sin = cos.to(target_dtype), sin.to(target_dtype)
    return cos, sin


def text_position_ids(
    seq_len: int, start_pos: float = 0, device: torch.device | None = None,
) -> torch.Tensor:
    """``[3, seq_len]`` for a pure-text span: all three grids advance together."""
    pos = torch.arange(seq_len, dtype=torch.float, device=device) + float(start_pos)
    return pos.unsqueeze(0).expand(3, -1).contiguous()


def image_position_ids(
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
    start_pos: float = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """``[3, t * h' * w']`` for one image, where ``h' = h // merge``.

    T is constant across a frame while H and W sweep the merged patch grid,
    all based at ``start_pos``; row-major over ``(t, h', w')``, the merger's
    token order.
    """
    t, h, w = (int(v) for v in grid_thw.tolist())
    h //= spatial_merge_size
    w //= spatial_merge_size

    def axis(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.float, device=device) + start_pos

    grids = torch.meshgrid(axis(t), axis(h), axis(w), indexing="ij")
    return torch.stack(grids, dim=0).reshape(3, -1)


def image_position_advance(
    grid_thw: torch.Tensor, spatial_merge_size: int,
) -> int:
    """How far one image moves the position cursor.

    ``max(h', w')`` positions, not its ``t * h' * w'`` tokens: the grids run
    in parallel.
    """
    _, h, w = (int(v) for v in grid_thw.tolist())
    return max(h, w) // spatial_merge_size


# --- GLM-5.4's layout --------------------------------------------------------


def glm_mrope_axes(mrope_section: Sequence[int]) -> torch.Tensor:
    """``[rotary_dim // 2]`` long: the grid (0 T, 1 H, 2 W) whose position each frequency
    dim turns by. Dim i takes grid ``i % 3``, or the next one with dims of its section left."""
    left = list(mrope_section)
    axes = []
    for dim in range(sum(left)):
        axis = dim % 3
        while not left[axis]:
            axis = (axis + 1) % 3
        left[axis] -= 1
        axes.append(axis)
    return torch.tensor(axes, dtype=torch.long)


def glm_mrope_cos_sin(
    position_ids_3d: torch.Tensor, inv_freq: torch.Tensor, axes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 cos/sin of shape ``[seq_len, rotary_dim // 2]`` from ``[3, seq_len]`` positions
    and ``glm_mrope_axes``: one angle per adjacent pair."""
    freqs = position_ids_3d.float().index_select(0, axes).transpose(0, 1) * inv_freq.float()
    return freqs.cos(), freqs.sin()


def apply_interleaved_mrope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x`` ``[seq_len, heads, rotary_dim]`` with each pair ``(x[2i], x[2i + 1])`` turned by
    ``glm_mrope_cos_sin``'s angle i, the pairs left where they are, as FlashInfer's interleaved
    RoPE leaves them. It computes in the wider of the two dtypes and returns ``x``'s."""
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(x.dtype)


def deinterleave_pairs(x: torch.Tensor) -> torch.Tensor:
    """``[x0, x2, ... | x1, x3, ...]``: the channel order transformers' GLM-5.4 rotates into. A dot
    product of two rows in one order doesn't see it; ``normalized_hadamard``'s rounding does."""
    return torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)


def hadamard_matrix(width: int, device: torch.device | None = None) -> torch.Tensor:
    """``[width, width]`` fp32: Sylvester's Hadamard matrix of 1 and -1, for a power-of-two ``width``."""
    if width < 1 or width & (width - 1):
        raise ValueError(f"a Hadamard transform needs a power-of-two width, not {width}")
    matrix = torch.ones(1, 1, dtype=torch.float32, device=device)
    while len(matrix) < width:
        matrix = torch.cat([torch.cat([matrix, matrix], dim=1), torch.cat([matrix, -matrix], dim=1)])
    return matrix


def normalized_hadamard(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """The last dim through the orthonormal Hadamard transform, ``matrix`` being its width's `hadamard_matrix`, in fp32
    and back to ``x``'s dtype. It keeps dot products and spreads each channel over all of them, which GLM-5.4's indexer
    does to its queries and keys before they round to bf16.

    The scale comes after the product. cuBLAS may multiply fp32 in TF32, which holds a bf16 ``x`` and the matrix's 1 and
    -1 exactly, and a scaled matrix only rounded."""
    with torch.autocast(x.device.type, enabled=False):
        return ((x.float() @ matrix) * matrix.shape[-1] ** -0.5).to(x.dtype)
