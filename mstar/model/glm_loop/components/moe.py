"""GLM-5.4's FFNs: GLM-5.2's, and the MoE block over experts a checkpoint stores in MXFP8 or NVFP4."""
from __future__ import annotations

import logging
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import divide
from mstar.model.components.block_scaled import e2m1_values
from mstar.model.components.moe import NoAuxTcRouter
from mstar.model.glm52.components import language_model
from mstar.model.glm52.components.moe import build_shared_expert
from mstar.model.glm_loop.config import BLOCK_SCALED, GlmLoopModelConfig
from mstar.platforms import current_platform
from mstar.utils.block_scaled_moe.nvfp4_mxfp8 import check_expert_shapes, expert_layout
from mstar.utils.fp8_block import E8M0_DTYPE, FP8_DTYPE

logger = logging.getLogger(__name__)

# Blackwell's data center GPUs: the compute capabilities whose TRT-LLM-gen GEMMs the kernels call
_CAPABILITIES = ((10, 0), (10, 3))


def on_blackwell(device: torch.device | str) -> bool:
    device = torch.device(device)
    return device.type == "cuda" and current_platform.cuda_capability(device) in _CAPABILITIES


def check_device(weight_format: str, device: torch.device | str, kernels: str) -> None:
    """Refuse a GPU that has no kernels for ``weight_format`` experts, before their checkpoint loads: the dequantized
    loop that ``kernels: reference`` and the CPU run is no way to serve."""
    device = torch.device(device)
    if device.type != "cuda" or kernels == "reference":
        return
    if not on_blackwell(device):
        capability = current_platform.cuda_capability(device)
        raise NotImplementedError(
            f"GLM-5.4's {weight_format} experts run on NVIDIA Blackwell data center GPUs (compute capability 10.0 and "
            f"10.3), and {device} is {current_platform.name} {capability or ''}: serve the block-fp8 checkpoint")
    from mstar.utils.block_scaled_moe.experts import check_cubins

    check_cubins()


def dense_from_bf16(
    formats: Iterable[str], device: torch.device | str, kernels: str, group: CommGroup | None = None,
) -> bool:
    """Whether the tuned kernels run the dense linears from bf16 weights, an fp8 checkpoint's too: on Blackwell, whose
    bf16 GEMMs are as fast as block fp8's at one row and faster past it. They beat MXFP8's, which also quantize their
    inputs, up to about 1,500 rows. Past that MXFP8's would take 2% off a step.

    It settles what each rank of ``group`` builds, so every one calls it before it builds the model, at the same point.
    All of them hold the weights one way: bf16 only where every GPU is such a one and says so. All of them raise where
    one can't serve the block-scaled ``formats`` (`check_device`), its own error on that rank."""
    refusal, bf16 = None, False
    try:
        for weight_format in formats:
            check_device(weight_format, device, kernels)
    except Exception as e:  # a GPU without the GEMMs, or a cubin or a driver query that fails, each its own type
        refusal = e
    if refusal is None and kernels == "auto":
        try:
            bf16 = on_blackwell(device)
        except Exception:
            logger.warning("%s didn't answer for its compute capability: no rank runs its dense linears from bf16",
                           device, exc_info=True)
    vote = int(bf16) if refusal is None else -1
    agreed = vote if group is None else group.agree([vote])[0]  # the least of the ranks' votes
    if refusal is not None:
        raise refusal
    if agreed < 0:
        raise RuntimeError("the GPU of another rank of this node can't serve the checkpoint's experts: see its error")
    return bool(agreed)


class BlockScaledSparseMoeBlock(nn.Module):
    """`Glm52SparseMoeBlock` over experts in MXFP8 or NVFP4, which `mstar.utils.block_scaled_moe` runs, router and all,
    as one op. Its GEMMs quantize each token's activations as well, by that token's own range.

    The experts keep the checkpoint's bytes, in uint8 containers that a cast to bf16 leaves alone: ``gate_up_proj`` with
    gate and up rows interleaved, as the kernels take them, ``down_proj``, and their block scales. A NVFP4 projection
    also has an fp32 scale (``_scale_2``). Under TP each rank holds a slice of every expert, gate and up by rows and
    down by columns, and its output is a partial sum.

    ``process_weights_after_loading`` puts them in the GEMMs' layout. On the CPU, and under ``kernels: reference``, they
    stay as they are and a loop dequantizes each expert a step hits."""

    def __init__(
        self, config: GlmLoopModelConfig, weight_format: str, comm_group: CommGroup | None = None,
        reduce_results: bool = True,
    ) -> None:
        """``reduce_results=False`` returns this rank's partial (routed + shared) for the caller to reduce."""
        super().__init__()
        self.weight_format, self.kernels = weight_format, config.kernels
        self.comm_group = comm_group = comm_group or CommGroup.trivial()
        self.reduce_results = reduce_results and comm_group.world_size > 1
        self.hidden_size, self.num_experts = config.hidden_size, config.n_routed_experts
        self.inter = divide(config.moe_intermediate_size, comm_group.world_size)
        self.gate = NoAuxTcRouter(
            hidden_size=config.hidden_size, n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok, routed_scaling_factor=config.routed_scaling_factor,
            norm_topk_prob=config.norm_topk_prob,
        )
        if not config.norm_topk_prob:
            raise ValueError("the block-scaled MoE op normalizes the routing weights, and norm_topk_prob is false")
        self.experts = nn.Module()
        shapes = {"gate_up_proj": (2 * self.inter, self.hidden_size), "down_proj": (self.hidden_size, self.inter)}
        for suffix, part in config.expert_parts(weight_format).items():
            for proj, (rows, cols) in shapes.items():
                if part.cols is None:
                    # one value an expert, and gate's and up's apart until they are seen to agree
                    held = torch.empty(self.num_experts, 2 if proj == "gate_up_proj" else 1, dtype=torch.float32)
                else:
                    held = torch.empty(self.num_experts, rows, -(-cols // part.cols), dtype=torch.uint8)
                self.experts.register_parameter(proj + suffix, nn.Parameter(held, requires_grad=False))
        self._attach_weight_loaders()
        self.shared_expert = build_shared_expert(config, comm_group=comm_group, reduce_results=False)
        # what the op reads beside the weights, made with the kernels' layout
        for name in ("counters", "counts", "expert_bounds", "ones", "gate_up_amax", "down_amax", "denominator"):
            self.register_buffer(name, None, persistent=False)
        self._op = None

    # -- loading ----------------------------------------------------------

    def _attach_weight_loaders(self) -> None:
        for param in self.experts.parameters():
            param.weight_loader = self._load

    def _apply(self, fn, recurse=True):
        # a new Parameter carries no loader over
        result = super()._apply(fn, recurse=recurse)
        self._attach_weight_loaders()
        return result

    def _load(self, param: nn.Parameter, loaded: torch.Tensor, shard_id: str) -> None:
        """One expert's part of ``param``, from the whole tensor or this rank's slice of it. ``shard_id``: ``gate:3``,
        ``up:3`` or ``down:3``."""
        kind, _, expert = shard_id.partition(":")
        dst = param.data[int(expert)]
        if param.dtype != torch.uint8:
            if loaded.numel() != 1:
                raise ValueError(f"expert {shard_id}'s scale has shape {tuple(loaded.shape)}, and it is one value")
            dst[1 if kind == "up" else 0] = loaded.reshape(())
            return
        # MXFP8's block scales are UE8M0, and its weights and NVFP4's block scales E4M3
        scales = self.experts.gate_up_proj_scale, self.experts.down_proj_scale
        ue8m0 = self.weight_format == "mxfp8" and any(param is scale for scale in scales)
        if loaded.dtype not in (torch.uint8, E8M0_DTYPE if ue8m0 else FP8_DTYPE):
            raise TypeError(f"expert {shard_id} holds {self.weight_format} bytes, and its tensor is {loaded.dtype}")
        dim, size = (1, dst.shape[1]) if kind == "down" else (0, self.inter)
        if kind != "down":
            dst = dst[1 if kind == "up" else 0::2]
        if loaded.shape[dim] == size * self.comm_group.world_size:
            loaded = loaded.narrow(dim, self.comm_group.rank * size, size)
        if loaded.shape != dst.shape:
            raise ValueError(f"expert {shard_id}'s tensor has shape {tuple(loaded.shape)}; expected this rank's "
                             f"{tuple(dst.shape)} or the whole tensor")
        dst.copy_(loaded.view(torch.uint8))

    @torch.no_grad()
    def process_weights_after_loading(self, device: torch.device | str | None = None) -> None:
        """Put the experts in the GEMMs' layout and load the kernels, which a CUDA graph can't do while it captures."""
        if self._op is not None:
            return
        del device  # the weights are on it
        exp, nvfp4 = self.experts, self.weight_format == "nvfp4"
        if nvfp4 and not torch.equal(exp.gate_up_proj_scale_2[:, 0], exp.gate_up_proj_scale_2[:, 1]):
            raise ValueError("an expert's gate_proj and up_proj have different weight_scale_2, and one GEMM runs both "
                             "at one scale")
        device = exp.down_proj_scale.device
        if device.type != "cuda" or self.kernels == "reference":
            self.gate.finalize_weights()
            return
        check_device(self.weight_format, device, self.kernels)
        check_expert_shapes(self.weight_format, self.hidden_size, self.inter)
        from mstar.utils.block_scaled_moe.experts import NUM_COUNTERS, load_kernels

        for weight, scale in self._operands():
            laid_weight, laid_scale = expert_layout(weight, scale)
            weight.copy_(laid_weight)
            scale.copy_(laid_scale)
            del laid_weight, laid_scale
        self.counters = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=device)
        self.counts = torch.zeros(self.num_experts, dtype=torch.int32, device=device)
        self.expert_bounds = torch.tensor([0, self.num_experts], dtype=torch.int32, device=device)
        self.ones = torch.ones(self.num_experts, dtype=torch.float32, device=device)
        if nvfp4:
            # the op scales an expert by amax / denominator
            self.gate_up_amax = exp.gate_up_proj_scale_2[:, 0].contiguous()
            self.down_amax = exp.down_proj_scale_2[:, 0].contiguous()
            self.denominator = torch.ones(1, dtype=torch.float32, device=device)
        (w13, s13), (w2, s2) = self._operands()
        load_kernels((w13, w2), (s13, s2), self.gate.top_k)
        self._op = torch.ops.mstar.block_scaled_moe

    # -- the step ---------------------------------------------------------

    @property
    def capturable(self) -> bool:
        """Whether a CUDA graph can capture the forward (`FusedMoeNode`): the dequantized loop reads which experts a
        step hit back to the host."""
        return self._op is not None

    def _operands(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Each projection's weights and block scales, viewed in the dtypes the kernels tell the formats by."""
        exp, nvfp4 = self.experts, self.weight_format == "nvfp4"
        return tuple(
            (getattr(exp, f"{proj}_packed").view(torch.uint8 if nvfp4 else FP8_DTYPE),
             getattr(exp, f"{proj}_scale").view(FP8_DTYPE if nvfp4 else torch.uint8))
            for proj in ("gate_up_proj", "down_proj"))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.view(-1, self.hidden_size).contiguous()
        # one reduction for both partials
        out = self._routed(flat) + self.shared_expert(flat)
        if self.reduce_results:
            out = self.comm_group.all_reduce(out)
        return out.view(hidden_states.shape)

    def _routed(self, flat: torch.Tensor) -> torch.Tensor:
        if self._op is None:
            return self._reference(flat)
        (w13, s13), (w2, s2) = self._operands()
        return self._op(
            flat, None, self.gate.weight, self.gate.e_score_correction_bias, self.counters, self.counts,
            self.expert_bounds, self.ones, w13, s13, w2, s2, self.gate_up_amax, self.denominator, self.down_amax,
            self.denominator, self.gate.top_k, self.gate.routed_scaling_factor, 0.0, 0.0,
        )

    def _reference(self, flat: torch.Tensor) -> torch.Tensor:
        """The routed experts one at a time, their weights dequantized and their activations as they come."""
        weights, ids, _ = self.gate(flat)
        out = torch.zeros_like(flat)
        for expert in ids.unique().tolist():
            token, slot = torch.where(ids == expert)
            gate_up, down = (self.dequantized(proj, expert).to(flat.dtype) for proj in ("gate_up_proj", "down_proj"))
            rows = flat[token]
            hidden = F.silu(rows @ gate_up[0::2].T) * (rows @ gate_up[1::2].T)
            out.index_add_(0, token, ((hidden @ down.T) * weights[token, slot, None]).to(out.dtype))
        return out

    def dequantized(self, proj: str, expert: int) -> torch.Tensor:
        """The fp32 weight of one expert's ``gate_up_proj`` or ``down_proj``, from the checkpoint's layout."""
        packed, scale = (getattr(self.experts, f"{proj}_{part}")[expert] for part in ("packed", "scale"))
        if self.weight_format == "nvfp4":
            values = e2m1_values(torch.stack((packed & 15, packed >> 4), dim=-1)).flatten(1)
            scales = scale.view(FP8_DTYPE).float() * getattr(self.experts, f"{proj}_scale_2")[expert, 0]
            return values * scales.repeat_interleave(16, dim=1)
        scales = scale.view(E8M0_DTYPE).float()
        return packed.view(FP8_DTYPE).float() * scales.repeat_interleave(32, dim=1)[:, : packed.shape[1]]


def build_mlp_for_layer(
    config: GlmLoopModelConfig, layer_idx: int, comm_group: CommGroup | None = None, reduce_results: bool = True,
) -> nn.Module:
    """The FFN of layer ``layer_idx``, in the format its checkpoint stores it. ``reduce_results=False``: it returns
    this rank's partial, unreduced."""
    weight_format = config.expert_format(layer_idx)
    if weight_format in BLOCK_SCALED:
        return BlockScaledSparseMoeBlock(config, weight_format, comm_group=comm_group, reduce_results=reduce_results)
    return language_model.build_mlp_for_layer(
        config, layer_idx, comm_group=comm_group, reduce_results=reduce_results)
