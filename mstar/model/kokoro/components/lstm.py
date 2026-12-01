"""Bidirectional LSTM over padded batches without packing.

``nn.utils.rnn.pack_padded_sequence`` needs the lengths on the host and drives
a data-dependent kernel schedule, which is why the reference runs one request
at a time. Running the backward direction over the *reversed valid prefix* of
each row instead gives the same result as packing: each direction starts from
a zero state at its own end of the valid span, and the padded tail only ever
produces outputs that are masked away.
"""

from __future__ import annotations

import torch
from torch import nn

from mstar.model.components.masking import length_mask
from mstar.model.kokoro.components.masking import mask_features, reverse_padded


@torch.library.custom_op("mstar::kokoro_lstm", mutates_args=())
def lstm_op(
    x: torch.Tensor, w_ih: torch.Tensor, w_hh: torch.Tensor, b_ih: torch.Tensor, b_hh: torch.Tensor
) -> torch.Tensor:
    """A batch-first single-layer LSTM from a zero state, ``[B, T, in] -> [B, T, hidden]``, as an opaque op: a
    compiled caller traces through it (Dynamo breaks the graph at ``nn.LSTM``)."""
    zeros = x.new_zeros(1, x.shape[0], w_hh.shape[1])
    out, _, _ = torch._VF.lstm(x, (zeros, zeros), [w_ih, w_hh, b_ih, b_hh], True, 1, 0.0, False, False, True)
    # cuDNN's output is time-major underneath; the fake below is contiguous
    return out.contiguous()


@lstm_op.register_fake
def _(x, w_ih, w_hh, b_ih, b_hh):
    return x.new_empty(x.shape[0], x.shape[1], w_hh.shape[1])


class MaskedBiLSTM(nn.Module):
    """Single-layer bidirectional LSTM, ``[B, T, in] -> [B, T, 2 * hidden]``.

    ``fwd`` and ``bwd`` hold the checkpoint's ``*_l0`` and ``*_l0_reverse``
    parameters respectively (see the weight loader) until ``fuse`` replaces
    them with ``fused``.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.fwd = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.bwd = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fused: nn.LSTM | None = None
        self._weights: tuple[torch.Tensor, ...] = ()

    @torch.no_grad()
    def fuse(self) -> None:
        """Replace the two directions with one LSTM of twice the width.

        Its weights are block-diagonal: each gate's first ``hidden`` rows read
        the forward input and state, the second the reversed input and the
        backward state, so the two directions stay independent while their
        time steps advance together. The recurrence is a chain of tiny,
        latency-bound kernels per step, so this halves the number of those
        steps. The result matches the two LSTMs to float rounding, not bit for bit
        (the wider GEMMs may reduce in another order).

        It runs once the checkpoint is in ``fwd`` and ``bwd``, and the fused
        LSTM takes their place in the module tree: a later ``.to()`` moves the
        weights that run, and the state dict holds them.
        """
        h, i = self.hidden_size, self.fwd.input_size
        ref = self.fwd.weight_ih_l0
        fused = nn.LSTM(2 * i, 2 * h, batch_first=True).to(device=ref.device, dtype=ref.dtype)
        for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            dst = getattr(fused, name)
            dst.zero_()
            for direction, (rows, cols) in enumerate(((0, 0), (h, i if "ih" in name else h))):
                src = getattr(self.bwd if direction else self.fwd, name)
                for gate in range(4):
                    block = src[gate * h : (gate + 1) * h]
                    r = gate * 2 * h + rows
                    if block.dim() == 1:
                        dst[r : r + h] = block
                    else:
                        dst[r : r + h, cols : cols + block.shape[1]] = block
        fused.flatten_parameters()
        self.fused = fused.eval().requires_grad_(False)
        self._weights = tuple(fused._flat_weights)
        del self.fwd, self.bwd

    def _apply(self, fn, recurse=True):
        out = super()._apply(fn, recurse)
        if self.fused is not None:
            # nn.LSTM re-flattens its weights on a move
            self._weights = tuple(self.fused._flat_weights)
        return out

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # the weights, not the nn.LSTM, which a compiled caller can't touch
        if not self._weights:
            raise ValueError("MaskedBiLSTM.fuse() must run once its weights are loaded")
        out = lstm_op(torch.cat([x, reverse_padded(x, lengths)], dim=-1), *self._weights)
        forward_out, backward_out = out.split(self.hidden_size, dim=-1)
        out = torch.cat([forward_out, reverse_padded(backward_out, lengths)], dim=-1)
        return mask_features(out, length_mask(lengths, x.shape[1]))
