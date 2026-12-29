"""GLM-5.4 against its reference (transformers' ``glm_loop``) on random weights: the two models around one set of
weights, and a driver that runs ours a step at a time through the real `Engine`, its KV pools, DSA resource and window
read, and collects every row's hidden states."""
from __future__ import annotations

import copy
import dataclasses
import math
import re
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial

import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.conductor.request_info import FINAL_PREFILL, CurrentForwardPassInfo
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.chunking import ChunkRange
from mstar.engine.engine import Engine, ExecutingBatch
from mstar.engine.resources import KVReqConfig, SamplingReqConfig
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.sampler.verify import greedy_verify
from mstar.engine.resources.step import StepContext
from mstar.engine.state import Span
from mstar.engine.state.adapters import kv_layouts
from mstar.engine.verify_cut import VERIFY_TOKENS
from mstar.model.base import serving_resources
from mstar.model.components.block_scaled import MXFP8, NVFP4
from mstar.model.components.glm_media import VISION, VISION_WALK
from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM
from mstar.model.glm_loop.config import KV, MTP_SEED, SAMPLER, GlmLoopModelConfig, GlmLoopVisionConfig
from mstar.model.glm_loop.glm_loop_model import GlmLoopModel
from mstar.model.glm_loop.submodules import GlmLoopLLMSubmodule
from mstar.model.keys import MIXED
from mstar.model.multimodal import MEDIA_LAYOUT, MediaPads
from mstar.model.multimodal_decoder import MediaPrompt
from mstar.model.submodule_base import HostRows, InputMetadata
from mstar.model.utils import process_weights_after_loading
from mstar.testing_utils.resource import StubResource
from mstar.utils.device import DeviceCapability
from mstar.utils.fp8_block import (
    Fp8BlockQuantConfig,
    dequantize_fp8_block_weight,
    quantize_fp8_block_weight,
    unswizzle_block_scales,
)
from mstar.worker.host_copies import HostCopies, verify_runs


class GreedySampler(StubResource):
    """Argmax in place of the Triton sampler; the Resource hooks are no-ops. It keeps the logits of the last step's
    sampled rows, and for each captured graph the tensor its replays write them to."""

    has_slot_masters = False    # a decode row's token comes in routed

    def __init__(self):
        super().__init__()
        # the graph being captured, None in an eager step
        self.capturing: tuple | None = None
        self.eager: torch.Tensor | None = None
        self.captured: dict[tuple, torch.Tensor] = {}

    def sample(self, request_ids, logits, **kwargs):
        kept = logits.detach().clone()
        if logits.is_cuda and torch.cuda.is_current_stream_capturing():
            self.captured[self.capturing] = kept
        else:
            self.eager = kept
        return logits.argmax(-1)


class DrawingSampler(StubResource):
    """Draws each request's reply at ``temperature`` (0: greedily) with noise its handle and the token's index fix. So a
    verify step draws what plain decode draws at the same tokens, and the two replies can be compared token by token.
    With ``masters`` it keeps each request's last token, which a decode row then reads in place of its routed one."""

    def __init__(self, temperature: float = 0.0, masters: bool = False):
        super().__init__()
        self.temperature, self.has_slot_masters = temperature, masters
        # the tokens each request has drawn, and the last of them
        self.drawn: dict[int, int] = {}
        self.last: dict[int, torch.Tensor] = {}

    def remove_request(self, request_id):
        # the next request to get the handle starts over
        self.drawn.pop(request_id, None)
        self.last.pop(request_id, None)

    def loopback_tokens(self, request_ids):
        return torch.stack([self.last[rid] for rid in request_ids])

    def _noised(self, logits: torch.Tensor, at: list[tuple[int, int]]) -> torch.Tensor:
        logits = logits.float().cpu()
        if not self.temperature:
            return logits
        noise = [torch.rand(logits.shape[-1], generator=torch.Generator().manual_seed(1_000_003 * rid + index))
                 for rid, index in at]
        return logits / self.temperature - torch.log(-torch.log(torch.stack(noise)))

    def sample(self, request_ids, logits, **kwargs):
        at = [(rid, self.drawn.get(rid, 0)) for rid in request_ids]
        self.drawn |= {rid: index + 1 for rid, index in at}
        tokens = self._noised(logits, at).argmax(-1).to(logits.device)
        self.last |= dict(zip(request_ids, tokens, strict=True))
        return tokens

    def verify(self, request_ids, logits, drafts):
        block = drafts.shape[1] + 1
        at = [(rid, self.drawn[rid] + j) for rid in request_ids for j in range(block)]
        tokens, accepted = greedy_verify(self._noised(logits, at), drafts.cpu())
        for rid, row, kept in zip(request_ids, tokens, accepted.tolist(), strict=True):
            self.drawn[rid] += kept + 1
            self.last[rid] = row[kept].to(logits.device)
        # a view with a stride, as the node's own sampler returns
        tokens = torch.stack([tokens, tokens], dim=-1)[..., 0]
        return tokens.to(logits.device), accepted.to(logits.device)


# -- the reference --------------------------------------------------------------------------------

def reference_config(config: GlmLoopModelConfig, vision: GlmLoopVisionConfig | None = None):
    """transformers' config for the model ``config`` describes."""
    from transformers.models.glm_loop.configuration_glm_loop import GlmLoopConfig

    from mstar.model.glm52.components.indexer import is_full_indexer_layer

    n = config.num_hidden_layers
    text = {name: getattr(config, name) for name in (
        "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "rms_norm_eps", "hidden_act",
        "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "index_n_heads",
        "index_head_dim", "index_topk", "first_k_dense_replace", "intermediate_size", "moe_intermediate_size",
        "n_routed_experts", "n_shared_experts", "num_experts_per_tok", "routed_scaling_factor", "norm_topk_prob",
        "max_position_embeddings", "pad_token_id", "loop_prelude_layers", "loop_layers", "loop_cycles",
        "loop_coda_layers", "loop_swa_window",
    )}
    v = vision or GlmLoopVisionConfig.reduced(config.hidden_size)
    out = GlmLoopConfig(
        text_config=dict(
            text, num_key_value_heads=config.num_attention_heads, eos_token_id=list(config.eos_token_ids),
            indexer_types=["full" if is_full_indexer_layer(config, i) else "shared" for i in range(n)],
            rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta,
                             "mrope_section": list(config.mrope_section)},
        ),
        vision_config={name: getattr(v, name) for name in (
            "depth", "hidden_size", "num_heads", "intermediate_size", "patch_size", "temporal_patch_size",
            "spatial_merge_size", "out_hidden_size", "projection_intermediate_size", "rms_norm_eps",
        )},
        **{name: getattr(v, name) for name in (
            "image_token_id", "video_token_id", "image_start_token_id", "image_end_token_id", "video_start_token_id",
            "video_end_token_id",
        )},
    )
    # sdpa and eager are one computation; eager is the one the reference writes out
    out._attn_implementation = out.text_config._attn_implementation = "eager"
    return out


def reference_model(config: GlmLoopModelConfig, seed: int = 0, vision: GlmLoopVisionConfig | None = None,
                    for_bf16: bool = False):
    """transformers' model with random fp32 weights at a scale every part of the model shows through: linears keep a
    unit input at unit size, so attention, the FFNs and the residual stream stay comparable, and each damp gate's logit
    is spread over about [-2, 2]. ``for_bf16``: weights a bf16 run can be judged on (`_steady`)."""
    from transformers.models.glm_loop.modeling_glm_loop import GlmLoopForConditionalGeneration

    torch.manual_seed(seed)
    model = GlmLoopForConditionalGeneration(reference_config(config, vision)).float().eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() < 2:
                continue
            fan_in = math.prod(param.shape[1:]) if "gate_up_proj" not in name and "experts.down" not in name else (
                param.shape[-1])
            torch.nn.init.normal_(param, std=1.0 if "embed_tokens" in name else fan_in ** -0.5)
        for cycle, gate in enumerate(model.model.language_model.loop_damp_gates):
            torch.nn.init.normal_(gate.weight, std=config.hidden_size ** -0.5)
            gate.bias.fill_(0.5 - cycle)
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                torch.nn.init.normal_(buffer, std=0.05)
        if for_bf16:
            _steady(model, config)
    return model


def _steady(model, config: GlmLoopModelConfig) -> None:
    """Change random weights so that bf16's rounding moves the logits little, and a wrong second pass moves them several
    times as far.

    Little: the weights are bf16 values, as a checkpoint's are; the layers add half as much to the residual stream; the
    routers' biases lie further apart than their scores, so no token's experts turn on a rounding; and the output head's
    rows differ in size, so few top tokens are near ties.

    Far: the second pass's gate is nearly open, and each head of a loop layer looks for the token
    ``loop_swa_window - 1`` or ``loop_swa_window`` positions back, the last one the window holds and the first it
    doesn't. Every embedding shares a direction that gives each token the same rope key, and a head's rope query is that
    key turned back by its distance, so a score is highest where the positions differ by it. Random heads spread over
    every position, and one position more or less in the window is below bf16's rounding.

    The sizes come from a sweep over the reference alone, its wrong variants and its bf16 run against its fp32 one.
    None was chosen on our model's output."""
    text, gen = model.model.language_model, torch.Generator().manual_seed(5)
    hidden, heads, nope = config.hidden_size, config.num_attention_heads, config.qk_nope_head_dim
    # each of the first ``pairs`` rope frequencies adds up to ``peak`` to a score
    pairs, peak = 8, 2.0
    size = (peak / config.softmax_scale) ** 0.5
    shared = torch.randint(0, 2, (hidden,), generator=gen) * 2.0 - 1
    # what a normed hidden state holds of the direction, as 1
    reads = shared * 2 ** 0.5 / hidden
    turn = config.rope_theta ** (-2.0 * torch.arange(pairs) / config.qk_rope_head_dim)
    text.embed_tokens.weight.add_(shared)
    model.lm_head.weight.mul_((0.7 * torch.randn(config.vocab_size, 1, generator=gen)).exp())
    for name, param in text.named_parameters():
        if name.endswith(("o_proj.weight", "down_proj.weight", "experts.down_proj")):
            param.mul_(0.5)
    for i in config.loop_layer_ids:
        attn = text.layers[i].self_attn
        key = attn.kv_a_proj_with_mqa.weight[config.kv_lora_rank:]
        key.zero_()
        key[0:2 * pairs:2] = size * reads
        # the query latent's first value, 8 against the others' 1, is the direction's alone
        attn.q_a_proj.weight[0] = 8 * reads
        first = 8 / (1 + 8 ** 2 / config.q_lora_rank) ** 0.5
        query = attn.q_b_proj.weight.view(heads, config.qk_head_dim, -1)
        query[:, :, 0] = 0
        query[:, nope:] = 0
        for head in range(heads):
            angle = turn * (config.loop_swa_window - 1 + head % 2)
            query[head, nope:nope + 2 * pairs:2, 0] = angle.cos() * size / first
            query[head, nope + 1:nope + 2 * pairs:2, 0] = -angle.sin() * size / first
    text.loop_damp_gates[-1].bias.fill_(3.0)
    for name, buffer in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            buffer.copy_(-2.0 * torch.arange(len(buffer)))
    for param in model.parameters():
        param.copy_(param.bfloat16())


def checkpoint_tensors(reference) -> Iterator[tuple[str, torch.Tensor]]:
    """The reference's text weights under the checkpoint's names, its stacked experts one by one."""
    for name, tensor in reference.state_dict().items():
        if name.startswith("model.visual."):
            continue
        if ".loop_damp_gates." in name:
            _, _, _, cycle, kind = name.split(".")
            yield f"loop_region_gate_1_{cycle}.{kind}", tensor
        elif name.endswith(".experts.gate_up_proj"):
            base = name.removesuffix("gate_up_proj")
            for e, both in enumerate(tensor):
                gate, up = both.chunk(2)
                yield f"{base}{e}.gate_proj.weight", gate
                yield f"{base}{e}.up_proj.weight", up
        elif name.endswith(".experts.down_proj"):
            base = name.removesuffix("down_proj")
            for e, down in enumerate(tensor):
                yield f"{base}{e}.down_proj.weight", down
        else:
            yield name, tensor


def mtp_tensors(reference, config: GlmLoopModelConfig) -> Iterator[tuple[str, torch.Tensor]]:
    """An MTP layer for the reference's checkpoint, which has none: its last layer with an indexer over again, behind a
    random fusion of its two inputs."""
    layer, n = max(config.index_layer_ids), config.num_hidden_layers
    prefix, hidden = f"model.language_model.layers.{layer}.", config.hidden_size
    for name, tensor in checkpoint_tensors(reference):
        if name.startswith(prefix):
            yield f"model.language_model.layers.{n}.{name.removeprefix(prefix)}", tensor
    fusion = torch.randn(hidden, 2 * hidden, generator=torch.Generator().manual_seed(6)) * (2 * hidden) ** -0.5
    for name, tensor in (("enorm", torch.ones(hidden)), ("hnorm", torch.ones(hidden)), ("eh_proj", fusion),
                         ("shared_head.norm", torch.ones(hidden))):
        yield f"model.language_model.layers.{n}.{name}.weight", tensor


def load_reference(reference, tensors: Mapping[str, torch.Tensor]):
    """A copy of ``reference`` on the text weights ``tensors``, which are named as `checkpoint_tensors` names them."""
    out = copy.deepcopy(reference)
    held = out.state_dict()
    with torch.no_grad():
        for name, tensor in tensors.items():
            if gate := re.fullmatch(r"loop_region_gate_1_(\d)\.(\w+)", name):
                held[f"model.language_model.loop_damp_gates.{gate[1]}.{gate[2]}"].copy_(tensor)
            elif expert := re.fullmatch(r"(.*\.experts)\.(\d+)\.(gate|up|down)_proj\.weight", name):
                stacked = held[f"{expert[1]}.{'down_proj' if expert[3] == 'down' else 'gate_up_proj'}"][int(expert[2])]
                if expert[3] != "down":
                    stacked = stacked.chunk(2)[expert[3] == "up"]
                stacked.copy_(tensor)
            else:
                held[name].copy_(tensor)
    return out


_QUANTIZED_LINEARS = re.compile(
    r"\.(self_attn\.(q_a_proj|kv_a_proj_with_mqa|q_b_proj|kv_b_proj|o_proj|indexer\.(wk|wq_b))"
    r"|mlp\.(shared_experts\.|experts\.\d+\.)?(gate_proj|up_proj|down_proj))\.weight$")


def quantized_checkpoint(
    tensors: Mapping[str, torch.Tensor], config: GlmLoopModelConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """``tensors``, an unquantized checkpoint, as ``config``'s block fp8, MXFP8 or NVFP4 one stores it, and the
    unquantized checkpoint that one stands for: its weights dequantized, in fp32."""
    held, plain = {}, {}
    for name, tensor in tensors.items():
        m = re.search(r"\.layers\.(\d+)\.mlp\.experts\.", name)
        nvfp4 = m is not None and config.expert_format(int(m[1])) == "nvfp4"
        if not nvfp4 and not (config.dense_fp8 and _QUANTIZED_LINEARS.search(name)):
            held[name] = plain[name] = tensor
            continue
        stem, weight = name.removesuffix("weight"), tensor.float()
        if isinstance(config.quantization_config, Fp8BlockQuantConfig):
            block = config.quantization_config.weight_block_size
            held[name], scales = quantize_fp8_block_weight(weight, block)
            held[f"{stem}weight_scale_inv"] = scales
            plain[name] = dequantize_fp8_block_weight(held[name], scales, block, torch.float32)
            continue
        kind = NVFP4 if nvfp4 else MXFP8
        rows, cols = weight.shape
        # one GEMM runs gate and up, so the export gives them one scale
        pair = [tensors[name.replace(".up_proj.", ".gate_proj.")], tensors[name.replace(".gate_proj.", ".up_proj.")]]
        scale_2 = max(float(each.abs().max()) for each in pair) / (6 * 448) if nvfp4 else None
        # a row whose last block is short is stored as it is
        q = kind.quantize(torch.nn.functional.pad(weight, (0, -cols % kind.block)), scale_2)
        plain[name] = kind.dequantize(q)[:, :cols]
        scales = unswizzle_block_scales(q.scale.view(torch.uint8), rows, -(-cols // kind.block))
        if nvfp4:
            held |= {name: q.data.view(torch.uint8), f"{stem}weight_scale": scales.view(torch.float8_e4m3fn),
                     f"{stem}weight_scale_2": q.tensor_scale.reshape(()), f"{stem}input_scale": torch.tensor(0.01)}
        else:
            held |= {name: q.data[:, :cols], f"{stem}weight_scale_inv": scales}
    return held, plain


def reference_in(reference, dtype: torch.dtype):
    """A copy of the reference in ``dtype``, as transformers loads one: the indexer's norm and the router's bias stay
    fp32 (its ``_keep_in_fp32_modules_strict``), and so do the buffers, the rotary frequencies among them."""
    out = copy.deepcopy(reference)
    for name, param in out.named_parameters():
        if "indexer.k_norm" not in name:
            param.data = param.data.to(dtype)
    return out


@torch.no_grad()
def reference_logits(reference, ids: torch.Tensor, **media) -> torch.Tensor:
    """Every row's fp32 logits for ``ids [T]``, run as one prompt with no cache."""
    device = next(reference.parameters()).device
    reference.model.rope_deltas = None
    out = reference(input_ids=ids[None].to(device), use_cache=False, **media)
    return out.logits[0].float()


# -- ours, through the engine ---------------------------------------------------------------------

@dataclass
class Media:
    """A prompt's media runs, and the tower's rows for them in prompt order."""

    layout: dict
    embeds: torch.Tensor


@dataclass
class Row:
    """One request: the tokens it ran, each one's hidden state after the final norm in an eager step, and the logits
    each step sampled from, by the position of their token."""

    ids: list[int] = field(default_factory=list)
    hidden: list[torch.Tensor] = field(default_factory=list)
    sampled: dict[int, torch.Tensor] = field(default_factory=dict)
    media: Media | None = None


class LoopEngine:
    """GLM-5.4's LLM node in a real `Engine`, driven a step at a time: teacher-forced with a greedy sampler (`prefill`,
    `decode`, `mixed`, `feed`), or generating its own replies (`generate`)."""

    def __init__(self, config: GlmLoopModelConfig, tensors: Iterator[tuple[str, torch.Tensor]] | None, *,
                 lm: GlmLoopForCausalLM | None = None, vision: bool = False, device: str = "cpu", page_size: int = 8,
                 max_num_pages: int = 1024, capture: tuple[list[int], list[int]] | None = None,
                 capture_mixed: tuple[list[int], list[int]] = ([], []),
                 sampler: StubResource | None = None, prune: bool = False, score_bytes: int | None = None,
                 fp8_kv: bool = False):
        """Around ``lm``, or a model loaded with ``tensors``, under the checkpoint's names. ``capture``: the decode
        batch sizes and the prefill token buckets to capture graphs for, which the steps that fit them then replay.
        ``capture_mixed``: a mixed step's batch sizes and token buckets, captured beside those of ``capture``. The
        steps with a part of a prompt take the buckets too.
        ``sampler``: `generate`'s, in the greedy one's place, or "own" for the node's own. ``prune``: a prompt step runs
        the last layer's FFN on its sampled rows alone, as served, which leaves `logits` no other row's.
        ``score_bytes``: the DSA resource's ``prefill_score_bytes``. ``fp8_kv``: the first pass's latents in fp8."""
        config = dataclasses.replace(config)
        model = GlmLoopModel("", config_variant="reduced", tokenizer_mode="byte", vision=vision)
        model.config = config
        if lm is None:
            lm = GlmLoopForCausalLM(config).to(config.dtype)
            lm.load_weights(tensors)
        lm.to(device)
        process_weights_after_loading(lm, torch.device(device))
        self.lm, self.model, self.page_size = lm.eval(), model, page_size
        self.node = GlmLoopLLMSubmodule(lm, config, media=VISION if vision else None)
        self.node.prune_prompt_rows &= prune
        pools = {"page_size": page_size, "max_num_pages": max_num_pages}
        serving = {"resources": {"kv": dict(pools), "kv_loop_swa": dict(pools)}}
        if fp8_kv:
            serving["resources"]["kv"]["quant"] = {"format": "fp8_e4m3fn"}
        if score_bytes is not None:
            serving["resources"]["index_keys"] = {"prefill_score_bytes": score_bytes}
        # the tower's node isn't here: its rows come in with the prompt
        resources = [spec for spec in serving_resources(model, serving) if "LLM" in spec.nodes]
        self.engine = Engine(None)  # no offload, so no runtime
        self.engine.load_model(
            {"LLM": self.node}, resources,
            parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0), device=torch.device(device),
            transfer_engine_info=TransferEngineInfo(
                my_entity_id="e", my_session_id="s", transfer_engine=LocalTransferEngine("localhost")),
            model=model,
        )
        self.engine.configure_chunking(model, serving)
        self.greedy = GreedySampler() if sampler is None else sampler
        if sampler != "own":
            self.engine._resources[SAMPLER] = self.engine._submodules["LLM"].resources[SAMPLER] = self.greedy
            self.node.node_resources[SAMPLER] = self.node.sampler.resource = self.greedy
        self.rows: dict[int, Row] = {}
        # the captured graph each step replayed, None for an eager one
        self.replays: list[tuple | None] = []
        # the worker's pinned copies of what each step's stop check reads
        self._copies = HostCopies(self.node.get_device(), DeviceCapability.of(self.node.get_device()))
        # on CUDA, the walk of each step of `generate`'s ``ahead``, and whether the GPU had yet to finish it when the
        # host had gone as far as `_decode_ahead` says
        self.in_flight: list[tuple[str, bool]] = []
        self._filler: tuple[torch.Tensor, int] | None = None
        if capture is not None:
            self._capture(*capture, *capture_mixed)
        self._seen: list[torch.Tensor] = []
        lm.model.register_forward_hook(lambda module, args, out: self._seen.append(out.detach().clone()))

    def _capture(self, decode_sizes: list[int], prefill_buckets: list[int], mixed_sizes: list[int],
                 mixed_buckets: list[int]) -> None:
        node, declare = self.node, self.node.declare_step
        node.DECODE_CAPTURE_BATCH_SIZES = node.MTP_CAPTURE_BATCH_SIZES = decode_sizes
        node.PREFILL_TOKEN_BUCKETS = node.PREFILL_MEDIA_TOKEN_BUCKETS = prefill_buckets
        node.MIXED_CAPTURE_BATCH_SIZES, node.MIXED_TOKEN_BUCKETS = mixed_sizes, mixed_buckets

        def declaring(*args, slot_lease=None, **kwargs):
            self.greedy.capturing = None if slot_lease is None else (slot_lease.bucket, slot_lease.slot)
            return declare(*args, slot_lease=slot_lease, **kwargs)

        if isinstance(self.greedy, GreedySampler):
            node.declare_step = declaring
        # as `EngineManager.warmup_all` does: the absorbed MLA's fused weight is a buffer built from parameters, which
        # freezing the node's parameters doesn't reach, and Inductor would trace a backward for it
        with torch.no_grad():
            self.engine.warmup()

    def prefill(
        self, prompts: dict[int, torch.Tensor], chunk: int | None = None, media: dict[int, Media] | None = None,
    ) -> None:
        """Prefill each request's whole prompt in one batch, or every ``chunk`` tokens of one request's."""
        media = media or {}
        for rid, ids in prompts.items():
            self.rows[rid] = Row(media=media.get(rid))
            self.engine.add_request(rid, self._request(ids, media.get(rid)))
        walk = VISION_WALK if media else "prefill"
        if chunk is None:
            self._step(walk, prompts, {rid: (0, len(ids)) for rid, ids in prompts.items()})
            return
        ((rid, ids),) = prompts.items()
        for start in range(0, len(ids), chunk):
            self._step(walk, prompts, {rid: (start, min(start + chunk, len(ids)))}, chunked=True)

    def _request(self, ids: torch.Tensor, media: Media | None, max_tokens: int | None = None,
                 temperature: float = 0.0) -> dict:
        """What the conductor opens a request with: each pool's layout of the prompt, whose window says what the pool
        lets go of, and the sampler's settings. ``max_tokens`` None: the rest of the window."""
        n = len(ids)
        caps = {"decode_loop": self.model.config.max_seq_len - n} if max_tokens is None else (
            self.model.get_loop_caps(max_output_tokens=max_tokens))
        if media is None:
            layout = self.model._state_layout((Span("ids", "prefill", n, n, "text_inputs"),))
        else:
            pads = MediaPads(ids, *(media.layout[key] for key in ("offset", "tokens", "output", "grid")))
            layout = self.model._media_prompt_output(MediaPrompt(pads, {}), None).metadata["state_layout"]
        configs = {SAMPLER: SamplingReqConfig(temperature=temperature, top_k=0, top_p=1.0)}
        for pool, labels in kv_layouts(self.model.declare_state(), layout, {}).items():
            configs[pool] = KVReqConfig()
            configs[pool].apply_conductor_config(
                kv_layout={label: each.row() for label, each in labels.items()},
                loop_caps=caps)
        return configs

    def decode(self, tokens: dict[int, int]) -> None:
        """One decode step feeding each request its token."""
        self._step("decode", {rid: torch.tensor([t]) for rid, t in tokens.items()}, {rid: (0, 1) for rid in tokens})

    def mixed(self, tokens: dict[int, int], chunks: dict[int, tuple[torch.Tensor, int, int]]) -> None:
        """One step that feeds each request of ``tokens`` its token and runs ``ids[start:end]`` of each prompt of
        ``chunks``, ``(ids, start, end)``, which opens its request on the first. With no decode row the step is a
        prefill one, as the scheduler labels it."""
        inputs, ranges = {rid: torch.tensor([t]) for rid, t in tokens.items()}, {rid: (0, 1) for rid in tokens}
        for rid, (ids, start, end) in chunks.items():
            if start == 0:
                self.rows[rid] = Row()
                self.engine.add_request(rid, self._request(ids, None))
            inputs[rid], ranges[rid] = ids, (start, end)
        self._step(MIXED if tokens else "prefill", inputs, ranges, chunked=True, decoding=frozenset(tokens))

    def feed(self, tokens: dict[int, torch.Tensor]) -> None:
        """Decode steps over equally long tails, a token of each request a step."""
        for step in zip(*(tail.tolist() for tail in tokens.values()), strict=True):
            self.decode(dict(zip(tokens, step, strict=True)))

    def generate(
        self, prompts: dict[int, torch.Tensor], max_tokens: int | dict[int, int], *, chunk: int | None = None,
        media: dict[int, Media] | None = None, temperature: float = 0.0, ignore_eos: bool = True,
        first_drafts: dict[int, list[int]] | None = None, ahead: bool = False,
        arriving: dict[int, torch.Tensor] | None = None,
    ) -> dict[int, list[int]]:
        """Each request's reply, as the worker makes it: its prompt whole or every ``chunk`` tokens, all prompts in one
        batch, then decode steps over the requests still going, each fed the run the last one emitted, which the
        engine's token cut ends under MTP. ``max_tokens``: every request's budget, or each one's. ``temperature`` is
        what the node's own sampler reads. ``first_drafts``: the replies each verify step's first draft is taken from,
        in the MTP layer's place. A captured step reads it from the seed's pool, as an eager one does. ``ahead``: each
        decode step is built, and planned where it replays a graph, before the last one's run is read, as the
        worker's async scheduling has it (`_decode_ahead`). ``arriving``: prompts that come in while the others decode
        ahead, a ``chunk`` of each in a step of its own after every decode step, and then join them."""
        media, arriving, runs = media or {}, arriving or {}, {}
        replies, settings = {rid: [] for rid in (*prompts, *arriving)}, {}
        budget = max_tokens if isinstance(max_tokens, dict) else dict.fromkeys(replies, max_tokens)
        for rid, ids in {**prompts, **arriving}.items():
            self.rows[rid] = Row(media=media.get(rid))
            configs = self._request(ids, media.get(rid), budget[rid], temperature)
            settings[rid] = dataclasses.replace(configs[SAMPLER], ignore_eos=ignore_eos)
            settings[rid].apply_conductor_config(seed=rid)
            self.engine.add_request(rid, {**configs, SAMPLER: settings[rid]})
            # the worker's admission, which gives a request the row a captured step reads its settings from
            sampler = self.engine._resources[SAMPLER]
            if sampler.ask(rid, "LLM", "prefill") is not None:
                sampler.reserve(rid, "LLM", "prefill", None)
        limits = {"budget": budget, "settings": settings}
        # there before any step: the copy waits for the GPU
        prompts, arriving = ({rid: ids.to(self.node.get_device()) for rid, ids in given.items()}
                             for given in (prompts, arriving))
        for _ in self._prompt_steps(prompts, runs, replies, chunk, limits, VISION_WALK if media else "prefill"):
            pass
        if ahead:
            self._decode_ahead(runs, replies, first_drafts, limits,
                               self._prompt_steps(arriving, runs, replies, chunk, limits, ahead=True))
        while runs:
            self._draft(runs, replies, first_drafts)
            _, out, stops = self._run("decode", runs, dict.fromkeys(runs, (0, 1)), **limits)
            for rid in list(runs):
                runs[rid] = out.per_rid_outputs[rid]["new_token"][0].reshape(-1)
                replies[rid] += runs[rid].tolist()
                # plain decode's loop ends at its cap, which the graph runtime counts
                if stops.get(rid) or (not self.node._drafts and len(replies[rid]) >= budget[rid]):
                    del runs[rid]
        self._seen.clear()
        return replies

    def _prompt_steps(self, prompts: dict[int, torch.Tensor], runs: dict[int, torch.Tensor],
                      replies: dict[int, list[int]], chunk: int | None, limits: dict, walk: str = "prefill",
                      ahead: bool = False):
        """The steps that run ``prompts``, whole or a ``chunk`` of each a step. The caller asks twice for each: once to
        launch it, which puts a request whose prompt ends into ``runs`` with the first token of its reply, still on the
        device, and once to read it. The first gives the event its rows land with (`_stage`). ``ahead``: the GPU has
        other work before it."""
        longest = max(map(len, prompts.values()), default=0)
        for start in range(0, longest, chunk or max(longest, 1)):
            going = {rid: ids for rid, ids in prompts.items() if start < len(ids)}
            ranges = {rid: (start, min(start + (chunk or longest), len(ids))) for rid, ids in going.items()}
            batch = self._batch(walk, going, None if chunk is None else ranges, **limits)
            if ahead:
                self._keep_gpu_busy()
            out = self._execute(batch)
            landed = self._stage(out)
            ended = [rid for rid, (_, end) in ranges.items() if end == len(prompts[rid])]
            runs |= {rid: out.per_rid_outputs[rid]["new_token"][0].reshape(-1) for rid in ended}
            yield landed
            stops, host = self._cut(batch, out, landed)
            tokens = host.buffers[self.node.token_stop.buffer].view(-1).tolist()
            sampled = dict(zip(host.request_ids, tokens, strict=False))
            for rid in going:
                if rid not in ended:
                    if isinstance(self.greedy, DrawingSampler):
                        self.greedy.drawn[rid] = 0    # nothing takes this token
                    continue
                if chunk is not None:
                    self.engine.release_chunk_inputs(rid, "LLM")
                replies[rid].append(sampled[rid])
                if limits["budget"][rid] == 1 or stops.get(rid):
                    del runs[rid]
            yield None

    def _draft(self, runs, replies: dict[int, list[int]], first_drafts: dict[int, list[int]] | None) -> None:
        for rid in runs if first_drafts else ():
            self._seeded("draft", rid).fill_((first_drafts[rid] + [0])[len(replies[rid])])

    def _decode_ahead(self, runs: dict[int, torch.Tensor], replies: dict[int, list[int]],
                      first_drafts: dict[int, list[int]] | None, limits: dict, arriving) -> None:
        """Every decode step of ``generate(ahead=True)``. The step after one is built over all its rows while none of
        its tokens is on the host, so a row the last step ended runs once more, and nothing takes what it emits. Each
        keeps its rows on the device, so a reply is read as the worker sends it, off the host's copy of the block.
        ``arriving``'s next prompt step is launched between the two, and neither is read before the next one is planned.

        On CUDA other work goes ahead of each step, so the GPU has yet to run it (`in_flight`) while the host launches
        or leases what follows a decode step, and while it plans the decode step after a prompt's. A plan that writes
        what a step before it still reads, or a replay over outputs not copied yet, then changes the reply. A node that
        plans on resident tables plans a decode step while the last one still runs. On another, the next step's admit
        waits for its counts."""
        batch = self._batch("decode", runs, **limits)
        while runs:
            self._draft(runs, replies, first_drafts)
            batch.rows_only = True
            self._keep_gpu_busy()
            out = self._execute(batch)
            assert out.rows_only and not out.per_rid_outputs
            landed, ran = self._stage(out), list(runs)
            self._note_in_flight("decode", landed)
            prompt = next(arriving, None)
            # a request whose prompt just ended brings its first token, as the worker routes it
            following = self._batch("decode", {**runs, **dict.fromkeys(ran)}, **limits)
            if self.engine.reserve_replay_slot(following) is not None:
                assert self.engine.pre_plan_for_batch(following), "a step with a captured graph wasn't planned ahead"
            self._note_in_flight("prefill", prompt)
            # a row that ended before this step was launched counts toward nothing, and one that joined wasn't in it
            for rid in batch.per_request_info.keys() - set(ran):
                del batch.per_request_info[rid]
            batch.request_ids = ran
            stops, host = self._cut(batch, out, landed)
            _, counts = verify_runs(host, VERIFY_TOKENS)
            emitted = dict(zip(host.request_ids, zip(host.buffers[VERIFY_TOKENS].tolist(), counts, strict=False),
                               strict=False))
            for rid in ran:
                block, count = emitted[rid]
                replies[rid] += block[:count]
                if stops.get(rid):
                    del runs[rid]
            next(arriving, None)
            batch = following
        self._execute(batch)    # launched before the last row's stop was read
        assert next(arriving, self) is self, "the replies ended before every prompt that was arriving did"

    def seed(self, rid: int) -> tuple[torch.Tensor, int]:
        """What ``rid``'s next verify step drafts from: the MTP layer's output, and the first draft."""
        return self._seeded("hidden", rid).float().clone(), int(self._seeded("draft", rid))

    def _seeded(self, name: str, rid: int) -> torch.Tensor:
        """``rid``'s row of the draft seeds' field ``name``, in their pool."""
        pool = self.engine._resources[MTP_SEED]
        (slot,) = pool._slots[rid].values()
        return (pool.block(name, 0) if pool.config.blocks[name].per_layer else pool.block(name))[slot.index]

    def _run(self, walk: str, inputs: dict[int, torch.Tensor], ranges: dict[int, tuple[int, int]],
             chunked: bool = False, budget: dict[int, int] | None = None, settings: dict | None = None,
             decoding: frozenset[int] = frozenset()):
        """One step through the engine: its batch, its outputs, a verify step's cut to what each row emits, and the
        loops each request's stop check named. ``decoding``: a mixed step's decode rows; its others are prompts."""
        chunks = {rid: part for rid, part in ranges.items() if rid not in decoding} if chunked else None
        batch = self._batch(walk, inputs, chunks, budget, settings, decoding)
        out = self._execute(batch)
        return batch, out, {} if settings is None else self._cut(batch, out, self._stage(out))[0]

    def _batch(self, walk: str, inputs: dict[int, torch.Tensor | None],
               chunks: dict[int, tuple[int, int]] | None = None, budget: dict[int, int] | None = None,
               settings: dict | None = None, decoding: frozenset[int] = frozenset()) -> ExecutingBatch:
        """A step's batch. ``chunks``: the part of its prompt each request's row runs. ``decoding``: a mixed step's
        decode rows. A request whose input is None reads the token its last step left on the device."""
        device, rids = self.node.get_device(), list(inputs)
        walks = {rid: "decode" if rid in decoding else "prefill" for rid in rids} if walk == MIXED else {}
        tensors, infos = {}, {}
        for rid, ids in inputs.items():
            row = self.rows[rid]
            tensors[rid] = {"text_inputs": [] if ids is None else [ids.to(device)]}
            metadata = {} if walks.get(rid, walk) == "decode" else {FINAL_PREFILL: True}
            if walk == VISION_WALK:
                metadata[MEDIA_LAYOUT] = row.media.layout
                tensors[rid][VISION.output] = [row.media.embeds.to(device, self.lm.embed_dtype)]
            infos[rid] = CurrentForwardPassInfo(
                request_id=f"wire-{rid}", rid_handle=rid, graph_walk=walks.get(rid, walk), fwd_index=0, random_seed=0,
                max_tokens=4096 if budget is None else budget[rid], dynamic_loop_iter_counts={}, step_metadata=metadata,
                resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0) if settings is None else settings[rid]})
        return ExecutingBatch(
            node_name="LLM", per_request_info=infos, per_request_input_tensors=tensors,
            per_request_input_metadata={rid: InputMetadata() for rid in rids},
            step_context=StepContext(
                request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False, request_walks=walks),
            chunk_ranges={
                rid: ChunkRange(start, end, len(inputs[rid]), end if start == 0 else end - start)
                for rid, (start, end) in (chunks or {}).items()},
        )

    def _execute(self, batch: ExecutingBatch):
        """The step's outputs, nothing of them read."""
        self.engine.prepare_inputs(batch)
        assert not batch.failed_requests, batch.failed_requests
        out = self.engine.exec_and_postprocess(batch)
        assert batch.admit_error is None, batch.admit_error
        self.engine.finalize_batch(batch)
        lease = batch.step_context.slot_lease
        self.replays.append(None if lease is None else (lease.bucket, lease.slot))
        return out

    def _keep_gpu_busy(self, seconds: float = 0.04) -> None:
        """On CUDA, queue about ``seconds`` of matrix products on the steps' stream, however fast the GPU is."""
        device = self.node.get_device()
        if device.type != "cuda":
            return
        if self._filler is None:
            matrix = torch.ones(8192, 8192, device=device)
            for _ in range(2):    # the first one also sets the library up
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                matrix @ matrix
                torch.cuda.synchronize(device)
            self._filler = matrix, math.ceil(seconds / (time.perf_counter() - start))
        matrix, products = self._filler
        for _ in range(products):
            matrix @ matrix

    def _note_in_flight(self, walk: str, landed: torch.Event | None) -> None:
        if landed is not None:
            self.in_flight.append((walk, not landed.query()))

    def _stage(self, out) -> torch.Event | None:
        """Queue the host's copy of what the stop check reads of a step, as the worker's GPU thread does: into pinned
        memory, right behind the step, since the next graph to replay may write over its outputs. The event that says
        it landed, or None on CPU, whose rows are on the host already."""
        device = self.node.get_device()
        if device.type != "cuda":
            return None
        self._copies.stage_host_rows(out)
        landed = torch.Event(device=device)
        landed.record(torch.accelerator.current_stream(device))
        return landed

    def _cut(self, batch: ExecutingBatch, out, landed: torch.Event | None) -> tuple[dict[int, set[str]], HostRows]:
        """Read the step's tokens off the copy `_stage` queued, once ``landed``: a verify step's cut to what each row
        emits. Returns the loops each request's stop check named, and the rows it read."""
        if landed is not None:
            landed.synchronize()
        _, host = self._copies.prematerialize_for_check_stop(out, landed, request_ids=batch.request_ids)
        if VERIFY_TOKENS in out.check_stop_buffers:
            self.engine.cut_verify_step(batch, out, host)
        return self.engine.check_stop_for_batch(batch, out.per_rid_outputs, host), host

    def _step(self, walk: str, inputs: dict[int, torch.Tensor], ranges: dict[int, tuple[int, int]],
              chunked: bool = False, decoding: frozenset[int] = frozenset()) -> None:
        self._run(walk, inputs, ranges, chunked, decoding=decoding)
        if self.replays[-1] is None:
            (hidden,), sampled = self._seen, self.greedy.eager
            self._seen.clear()
            spans = [end - start for start, end in ranges.values()]
            # pruned, a step with a prompt returned its sampled rows alone
            if walk == "decode" or not self.node.prune_prompt_rows:
                for rid, part in zip(ranges, hidden[: sum(spans)].split(spans), strict=True):
                    self.rows[rid].hidden.append(part)
        else:
            sampled = self.greedy.captured[self.replays[-1]]
        for i, (rid, (start, end)) in enumerate(ranges.items()):
            row = self.rows[rid]
            row.ids += inputs[rid][start:end].tolist()
            row.sampled[len(row.ids) - 1] = sampled[i].float().cpu()
            if chunked and rid not in decoding and end == len(inputs[rid]):
                self.engine.release_chunk_inputs(rid, "LLM")

    @torch.no_grad()
    def logits(self, rid: int) -> torch.Tensor:
        """Every row's fp32 logits of the tokens ``rid`` has run, each of them in an eager step."""
        return self.lm.logits(torch.cat(self.rows[rid].hidden)).float()

    def sampled(self, rid: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The positions ``rid``'s steps sampled after, and the fp32 logits at each."""
        held = self.rows[rid].sampled
        return torch.tensor(list(held)), torch.stack(list(held.values()))


# -- the comparison -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Agreement:
    max_abs: float
    min_cos: float
    argmax: float    # the share of rows whose top token agrees
    rows: int

    def within(self, max_abs: float, min_cos: float) -> bool:
        return self.max_abs <= max_abs and self.min_cos >= min_cos and self.argmax == 1.0


def compare(ours: torch.Tensor, theirs: torch.Tensor) -> Agreement:
    """Two models' logits ``[T, vocab]``, row by row."""
    ours, theirs = ours.double().cpu(), theirs.double().cpu()
    assert ours.shape == theirs.shape, (ours.shape, theirs.shape)
    return Agreement(
        max_abs=float((ours - theirs).abs().max()),
        min_cos=float(torch.nn.functional.cosine_similarity(ours, theirs, dim=-1).min()),
        argmax=float((ours.argmax(-1) == theirs.argmax(-1)).double().mean()),
        rows=ours.shape[0],
    )


def rmse(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    """The root mean square difference of two models' logits: a scale of their rounding that one row can't set."""
    return float((ours.double().cpu() - theirs.double().cpu()).pow(2).mean().sqrt())


def media_prompt(config: GlmLoopModelConfig, vision: GlmLoopVisionConfig, reference, spec: list, seed: int = 0):
    """A prompt from ``spec``: an int is that many random text tokens, ``("image", h, w)`` an image of that patch grid
    and ``("video", t, h, w)`` a video, each frame group between the image sentinels with text after it, as the
    checkpoint's processor writes one. Returns its ids, our `Media` on the reference tower's rows, and the reference's
    keyword arguments."""
    gen, merge = torch.Generator().manual_seed(seed), vision.spatial_merge_size
    ids: list[int] = []
    kinds: list[int] = []
    layout = {"offset": [], "tokens": [], "grid": [], "output": []}
    pixels, grids = {"image": [], "video": []}, {"image": [], "video": []}
    order: list[tuple[str, int]] = []

    def text(tokens: list[int]) -> None:
        ids.extend(tokens)
        kinds.extend([0] * len(tokens))

    def words(n: int) -> list[int]:
        return torch.randint(1, 200, (n,), generator=gen).tolist()

    def run(kind: str, h: int, w: int) -> None:
        tokens = h * w // merge ** 2
        layout["offset"].append(len(ids))
        layout["tokens"].append(tokens)
        layout["grid"].append((1, h, w))
        layout["output"].append(VISION.output)
        ids.extend([vision.image_token_id] * tokens)
        kinds.extend([1 if kind == "image" else 2] * tokens)
        order.append((kind, tokens))

    for item in spec:
        if isinstance(item, int):
            text(words(item))
            continue
        kind, *grid = item
        t, h, w = grid if kind == "video" else (1, *grid)
        if kind == "video":
            text([vision.video_start_token_id])
        for _ in range(t):
            text([vision.image_start_token_id])
            run(kind, h, w)
            text([vision.image_end_token_id])
            if kind == "video":
                text(words(3))
        if kind == "video":
            text([vision.video_end_token_id])
        patch = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
        pixels[kind].append(torch.randn(t * h * w, patch, generator=gen))
        grids[kind].append((t, h, w))
    device = next(reference.parameters()).device
    dtype = reference.model.visual.dtype
    kwargs = {"mm_token_type_ids": torch.tensor([kinds], device=device)}
    rows = {}
    with torch.no_grad():
        for kind, suffix, features in (("image", "", reference.model.get_image_features),
                                       ("video", "_videos", reference.model.get_video_features)):
            if not grids[kind]:
                continue
            grid = torch.tensor(grids[kind], device=device)
            kwargs[f"pixel_values{suffix}"] = torch.cat(pixels[kind]).to(device, dtype)
            kwargs[f"{kind}_grid_thw"] = grid
            rows[kind] = torch.cat(features(kwargs[f"pixel_values{suffix}"], grid).pooler_output)
    taken = dict.fromkeys(rows, 0)
    embeds = []
    for kind, tokens in order:
        embeds.append(rows[kind][taken[kind]:taken[kind] + tokens])
        taken[kind] += tokens
    return torch.tensor(ids), Media(layout, torch.cat(embeds)), kwargs


def grow_media_kwargs(kwargs: dict, tokens: int) -> dict:
    """The reference's keyword arguments for the prompt with ``tokens`` text tokens after it."""
    kinds = kwargs["mm_token_type_ids"]
    return {**kwargs, "mm_token_type_ids": torch.cat([kinds, kinds.new_zeros(1, tokens)], dim=1)}


# -- one second pass ------------------------------------------------------------------------------

class SecondPasses:
    """What each loop layer's second pass was given and gave, over an engine's eager steps on one request: its input
    rows and their ropes, the positions they pick in the first bank, the latents both passes wrote, and its output. All
    by position, so `expected` can compute the pass again from the numbers alone."""

    def __init__(self, engine: LoopEngine, rid: int):
        self.engine, self.rid = engine, rid
        layers = engine.lm.model.layers
        self.layers = {i: layers[i].self_attn for i in engine.lm.config.loop_layer_ids}
        self.seen = {i: {name: [] for name in ("hidden", "cos", "sin", "slots", "out", "first", "second")}
                     for i in self.layers}
        for i, attn in self.layers.items():
            attn.register_forward_pre_hook(partial(self._before, self.seen[i]), with_kwargs=True)
            attn.register_forward_hook(partial(self._after, self.seen[i]), with_kwargs=True)

    @staticmethod
    def _cycle(args, kwargs) -> int:
        return kwargs.get("cycle", args[2] if len(args) > 2 else 0)

    def _before(self, seen, attn, args, kwargs) -> None:
        if self._cycle(args, kwargs):
            hidden, (cos, sin, *_) = args[0], args[1] if len(args) > 1 else kwargs["ropes"]
            picks = attn._first_picks
            seen["hidden"].append(hidden.detach().clone())
            seen["cos"].append(cos.detach().clone())
            seen["sin"].append(sin.detach().clone())
            seen["slots"] += [None] * len(hidden) if picks is None else list(picks.detach().clone())

    def _after(self, seen, attn, args, kwargs, out) -> None:
        cycle = self._cycle(args, kwargs)
        # off the pages, so whichever kernel wrote them
        state, layer = attn.loop_state if cycle else attn.state, int(attn.layer)
        _, pages, slots = state._slots(layer)
        seen["second" if cycle else "first"].append(state._views[layer][pages.long(), slots.long()].detach().clone())
        if cycle:
            seen["out"].append(out.detach().clone())

    def out(self, layer: int) -> torch.Tensor:
        return torch.cat(self.seen[layer]["out"]).double()

    def picked(self, layer: int) -> torch.Tensor:
        """``[T, T]``: the positions of the first bank each row attends."""
        slots = self.seen[layer]["slots"]
        pool = self.engine.engine._resources[KV]
        pages = pool._streams[self.rid]["main"].page_indices
        n, size = len(slots), self.engine.page_size
        device = self.seen[layer]["out"][0].device
        # where in the prompt each of the pool's slots lies
        where = torch.full(((max(pages) + 1) * size,), -1, device=device)
        for i, page in enumerate(pages):
            where[page * size:(page + 1) * size] = torch.arange(i * size, (i + 1) * size, device=device)
        out = torch.ones(n, n, dtype=torch.bool, device=device).tril()
        for row, picks in enumerate(slots):
            if picks is not None:
                at = where[picks[picks >= 0].long()]
                assert at.min() >= 0 and at.max() <= row and len(at.unique()) == len(at)
                out[row] = False
                out[row, at] = True
        return out

    @torch.no_grad()
    def expected(self, layer: int, reference, picked: torch.Tensor, *, window: int | None = None, once: bool = False,
                 rounded: bool = False) -> torch.Tensor:
        """The pass in fp64 on ``reference``'s weights: one softmax over the first bank at ``picked`` and the second in
        the last ``window`` positions. ``once`` leaves a position both hold to the first. ``rounded`` rounds what each
        step of it gives to bf16, which is the error a bf16 run of it can't be asked to beat."""
        config, seen = self.engine.lm.config, {k: torch.cat(v).double() for k, v in self.seen[layer].items()
                                               if k != "slots"}
        attn = reference.model.language_model.layers[layer].self_attn
        window = window or config.loop_swa_window
        rank, nope, heads = config.kv_lora_rank, config.qk_nope_head_dim, config.num_attention_heads

        def held(x: torch.Tensor) -> torch.Tensor:
            return x.bfloat16().double() if rounded else x

        q = held(seen["hidden"] @ attn.q_a_proj.weight.double().T)
        q = held(q * (q.pow(2).mean(-1, keepdim=True) + config.rms_norm_eps).rsqrt()
                 * attn.q_a_layernorm.weight.double())
        q = held(q @ attn.q_b_proj.weight.double().T).view(len(q), heads, -1)
        up, value = attn.kv_b_proj.weight.double().view(heads, -1, rank).split([nope, config.v_head_dim], dim=1)
        content = held(torch.einsum("thd,hdl->thl", q[..., :nope], up))
        even, odd = q[..., nope::2], q[..., nope + 1::2]
        cos, sin = seen["cos"][:, None], seen["sin"][:, None]
        turned = held(torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2))
        query = torch.cat((content, turned), dim=-1)

        at = torch.arange(len(q), device=q.device)
        back = at[:, None] - at[None]
        inside = (back >= 0) & (back < window)
        if once:
            inside &= ~picked
        attended = torch.cat((picked, inside), dim=1)
        latents = torch.cat((seen["first"], seen["second"]))
        out = []
        for part, mask in zip(query.split(256), attended.split(256), strict=True):
            scores = torch.einsum("thl,sl->ths", part, latents) * config.softmax_scale
            weights = scores.masked_fill(~mask[:, None], float("-inf")).softmax(-1)
            out.append(weights @ latents[:, :rank])
        out = held(torch.einsum("thl,hdl->thd", held(torch.cat(out)), value))
        return held(out.flatten(1) @ attn.o_proj.weight.double().T)
