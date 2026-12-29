"""AR submodule for GLM-5.4's text model."""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch
from torch import nn

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.accelerator_graph_config import (
    AcceleratorGraphConfig,
    BatchedAcceleratorGraphConfig,
    decode_rows_then_prompt,
)
from mstar.engine.state import (
    PREFILL_CHUNK_TOKENS,
    ArrayStep,
    SampleStep,
    Segment,
    SubmoduleStep,
    at_last_token,
    positions,
    sample,
    settle,
    verify,
)
from mstar.model.components.mrope import layout_position_ids, mrope_position_ids
from mstar.model.components.mtp_prefill import mtp_prefill_key, pair_last, shifted
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder
from mstar.model.glm52.submodules import FusedMoeNode, PackedPrefillConfig
from mstar.model.glm_loop.components.attention import StepRopes
from mstar.model.glm_loop.config import INDEX_KEYS, KV, KV_LOOP_SWA, MTP_SEED, SAMPLER, GlmLoopModelConfig
from mstar.model.keys import MIXED
from mstar.model.multimodal import MEDIA_EMBEDS, MEDIA_MASK, MediaEncoder
from mstar.model.submodule_base import ARNodeInputs, InputMetadata, ModelInputsFromEngine

# The captures of steps that hold part of a text prompt, their walk's name and their key on `prefill`
# (`GlmLoopLLMSubmodule._capture_key`)
CHUNK = "chunk"
# a media step's 3D mRoPE positions, [3, tokens]
MROPE_IDS = "mrope_ids"
# Under MTP, the token after each prompt row's chunk, [rows]: its id, or SAMPLED where the chunk ends its prompt and the
# step samples it, or MEDIA where it is one of a media run's, whose embedding is then the row's in MTP_NEXT_MEDIA
MTP_NEXT, MTP_NEXT_MEDIA = "mtp_next", "mtp_next_media"
SAMPLED, MEDIA = -1, -2
# and in a media step the position of the token after each one, [3, tokens]
MTP_MROPE_IDS = "mtp_mrope_ids"


class GlmLoopLLMSubmodule(FusedMoeNode, SampledTokenDecoder):
    """The looped stack and its head as one TP node, on the VLM scaffold's walks: ``prefill``, ``prefill_vision`` for a
    prompt with images or videos, ``decode``, and ``mixed``, a step of decode rows and chunks of text prompts. ``KV``
    counts each row's mRoPE position, which a media run moves by its grid; DSA and the loop's window go by the entries
    a row holds. Both read each query row over its own prefix, so a mixed step runs its rows as their own walks' steps
    would.

    With ``mtp_num_draft_tokens`` k, a decode step verifies k drafts of the checkpoint's MTP layer (`_verify`) and emits
    a run, which the engine's token cut ends, a prompt step seeds the first one (`_forward`), and no step is mixed. A
    verify row reads its anchor, the last token it emitted, off the sampler. On Blackwell it reads its place in both
    pools off their resident tables too, so the next step is planned and launched while this one runs. Elsewhere, as
    both pools are rewound, its admit waits for this one's counts (`Engine._plan_verify_ahead`)."""

    KV_CACHE = KV
    SAMPLER = SAMPLER
    PREFILL_WALK = "prefill"
    PREFILL_TOKEN_BUCKETS = [32, 64, 128, 256, 512, 1024, 2048]
    PREFILL_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16]
    # the most tokens of a step that holds text prompts, mixed or not, which every reply waits for
    # (`GlmLoopModel.get_chunking_policies`): the largest captured bucket, so each replays
    MAX_MIXED_TOKENS = 2048
    MIXED_TOKEN_BUCKETS = [128, 256, 512, 1024, MAX_MIXED_TOKENS]
    # The same of a prompt step under MTP, which holds no reply's row: a verify step runs between two of them, so a
    # longer one also halves how many of those a long prompt waits for.
    MTP_PROMPT_TOKENS = 4096
    # no kernel here is sized to a mixed step's prompt rows
    MIXED_MAX_PREFILL_ROWS = None
    # a step holds one part of a long prompt or a few, beside short ones
    CHUNK_CAPTURE_BATCH_SIZES = [1, 4, 16]
    # a verify step runs k + 1 rows a request, so its captures pad less coarsely
    MTP_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64]
    # a decoder layer's frames are traced once per kind: dense, MoE, MoE on the loop's second pass, and the layer whose
    # FFN runs on some of the rows alone (the stack's last, or the MTP layer)
    compiled_entries_per_shape = 4
    # the uncaptured steps run eager: their frames would key on each prompt's length
    disable_torch_compile = True

    def __init__(
        self, language_model: nn.Module, config: GlmLoopModelConfig, media: MediaEncoder | None = None,
        spatial_merge_size: int = 2,
    ) -> None:
        super().__init__(language_model, config, () if media is None else (media,))
        # patches a merged token spans along each axis, for the mRoPE grids
        self._merge_size = spatial_merge_size
        self._capture_block_warned = False
        self._drafts = config.mtp_num_draft_tokens
        if self._drafts:
            self.PREFILL_TOKEN_BUCKETS = [*self.PREFILL_TOKEN_BUCKETS, self.MTP_PROMPT_TOKENS]
            self.MIXED_TOKEN_BUCKETS = [*self.MIXED_TOKEN_BUCKETS, self.MTP_PROMPT_TOKENS]
            self._asynchronous = self.verify_ahead_optional = self.verify_ahead_waits = True
            self.token_stop = dataclasses.replace(
                self.token_stop, runtime_check=False, verify_walk=self.DECODE_WALK)
        # The last layer's FFN runs on the rows a prompt step samples alone. They then take the small-batch MoE kernels,
        # which moves the first token's numerics, so `kernels: reference` runs every row. Under MTP every row runs too:
        # the MTP layer reads them all.
        self.prune_prompt_rows = config.tuned_kernels and not self._drafts

    @property
    def language_model(self) -> nn.Module:
        return self.model

    @property
    def lm_head(self) -> nn.Module:
        return self.model.lm_head

    def resident_walks(self) -> frozenset[str]:
        # a verify step then places its rows by the lengths the last one left on the device, and waits for no count
        return frozenset({self.DECODE_WALK}) if self._drafts else super().resident_walks()

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        super().bind_state(handles)
        self.kv_loop_swa = handles[KV_LOOP_SWA]
        self.seed = handles.get(MTP_SEED)

    # -- captures ---------------------------------------------------------

    def get_accelerator_graph_configs(
        self, device: torch.device, tp_world_size: int = 1,
    ) -> list[AcceleratorGraphConfig]:
        """Decode, text prefill of whole prompts and of parts of them, mixed without MTP, and with vision a media
        prompt's prefill, which brings its positions as an input."""
        if self._moe_capture_blocked(tp_world_size):
            return []

        def packed(walk: str, buckets: list[int], batch_sizes: list[int], **layout: Any) -> PackedPrefillConfig:
            return PackedPrefillConfig(
                max_row_tokens=self.config.max_seq_len,
                capture_graph_walk=walk,
                capture_token_lengths=list(buckets),
                make_node_input=lambda n: ARNodeInputs(
                    input_ids=torch.zeros(n, dtype=torch.long, device=device), input_seq_len=n,
                ),
                capture_batch_sizes=list(batch_sizes),
                compile=self.config.graph_compile, compile_mode=self.capture_compile_mode(walk),
                **layout,
            )

        configs = [
            BatchedAcceleratorGraphConfig(
                capture_graph_walk=self.DECODE_WALK,
                single_request_inputs=self._decode_capture_row(device),
                capture_batch_sizes=self._decode_capture_batch_sizes(),
                compile=self.config.graph_compile, compile_mode=self.capture_compile_mode(self.DECODE_WALK),
            ),
            packed(self.PREFILL_WALK, self.PREFILL_TOKEN_BUCKETS,
                   self.config.prefill_capture_batch_sizes or self.PREFILL_CAPTURE_BATCH_SIZES),
            packed(CHUNK, self.MIXED_TOKEN_BUCKETS,
                   self.config.prefill_capture_batch_sizes or self.CHUNK_CAPTURE_BATCH_SIZES,
                   replay_graph_walks=[CHUNK, self.PREFILL_WALK], additional_key_info=CHUNK),
        ]
        if not self._drafts:
            configs.append(packed(MIXED, self.MIXED_TOKEN_BUCKETS, self.MIXED_CAPTURE_BATCH_SIZES,
                                  token_layout=decode_rows_then_prompt))
        for walk in sorted(self._media_walks):
            configs.append(PackedPrefillConfig(
                max_row_tokens=self.config.max_seq_len,
                capture_graph_walk=walk,
                capture_token_lengths=list(self.PREFILL_MEDIA_TOKEN_BUCKETS),
                make_node_input=functools.partial(self._media_capture_row, device),
                # a deployment's own prefill batch sizes, up to the rows a media step takes
                capture_batch_sizes=[
                    n for n in self.config.prefill_capture_batch_sizes or self.PREFILL_MEDIA_CAPTURE_BATCH_SIZES
                    if n <= self.max_batch_size(walk)],
                compile=self.config.graph_compile, compile_mode=self.capture_compile_mode(walk),
                input_seq_dims={MEDIA_EMBEDS: 0, MEDIA_MASK: 0, MROPE_IDS: 1, MTP_MROPE_IDS: 1},
            ))
        return configs

    def _media_capture_row(self, device: torch.device, n: int) -> ARNodeInputs:
        # placed as a media prompt's row is (`prompt_positions`), so the capture's position buffers hold its dtype
        row = super()._media_capture_row(device, n)
        row.custom_pos_ids = torch.zeros((3, n), device=device)
        return row

    def _decode_capture_batch_sizes(self) -> list[int]:
        """A captured step's rows, k + 1 a request, are one sparse plan, which takes as many as a prefill chunk's. A k
        past that leaves no size, and decode runs eager."""
        if not self._drafts:
            return self.DECODE_CAPTURE_BATCH_SIZES
        return [n for n in self.MTP_CAPTURE_BATCH_SIZES if n * (self._drafts + 1) <= PREFILL_CHUNK_TOKENS]

    # -- the step ---------------------------------------------------------

    def prepare_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: NameToTensorList, has_loopback: bool = False,
        **kwargs: Any,
    ) -> ARNodeInputs:
        row = super().prepare_inputs(graph_walk, fwd_info, inputs, has_loopback=has_loopback, **kwargs)
        # here, so the refusal fails this request and not its batch (process_prompt refuses it first, as a 400)
        if graph_walk != self.DECODE_WALK and row.input_seq_len > self.config.max_prompt_tokens:
            raise RuntimeError(f"request {fwd_info.request_id}: a prompt of {row.input_seq_len} tokens exceeds the "
                               f"{self.config.max_prompt_tokens} served")
        return row

    def prompt_positions(self, start: int, layout: dict, num_tokens: int) -> tuple[torch.Tensor, int]:
        """A media prompt's ``[3, tokens]`` positions: text takes one a token on every axis, and an image or a video's
        frame group holds T and sweeps H and W from the cursor, which it moves by its longer side."""
        return layout_position_ids(layout, self._merge_size, num_tokens, start)

    def split_inputs(
        self, graph_walk: str, fwd_info: CurrentForwardPassInfo, inputs: ARNodeInputs, start: int, end: int,
    ) -> ARNodeInputs:
        cut = super().split_inputs(graph_walk, fwd_info, inputs, start, end)
        if not self._drafts or end == inputs.input_seq_len:
            return cut
        # the MTP layer pairs the chunk's last row with the next chunk's first token
        cut.kwargs = {MTP_NEXT: inputs.input_ids[end:end + 1]}
        if inputs.custom_pos_ids is not None:
            cut.kwargs[MTP_MROPE_IDS] = inputs.custom_pos_ids[:, end:end + 1]
        mask = inputs.tensor_inputs.get(MEDIA_MASK)
        if mask is not None and mask[end]:
            row = int(np.count_nonzero(mask[:end].numpy()))
            cut.kwargs[MTP_NEXT] = inputs.input_ids.new_full((1,), MEDIA)
            cut.kwargs[MTP_NEXT_MEDIA] = inputs.tensor_inputs[MEDIA_EMBEDS][row:row + 1]
        return cut

    def cg_key_info(
        self, graph_walk: str, per_request_info: Mapping[int, CurrentForwardPassInfo],
        per_request_input_metadata: Mapping[int, InputMetadata] | None = None, **kwargs: Any,
    ) -> str | None:
        # the key `declare_step` stamps, from the engine's metadata where it reads each row's inputs
        return self._capture_key(graph_walk, (per_request_input_metadata or {}).values())

    def _capture_key(self, graph_walk: str, rows: Iterable[InputMetadata | ARNodeInputs]) -> str | None:
        """Which of its walk's captures a step replays. A text prefill's own hold whole prompts: they score their rows'
        keys alone, and under MTP pair each row's last token with the one the step samples. A step with a part of a
        prompt that needs more, an earlier part's keys or the next one's first token, replays the ones on `CHUNK`."""
        if graph_walk == self.PREFILL_WALK:
            more = any(row.chunk_start or (self._drafts and not row.is_final_chunk) for row in rows)
            return CHUNK if more else None
        if graph_walk == CHUNK:
            return CHUNK
        return mtp_prefill_key(rows) if self._drafts and graph_walk != self.DECODE_WALK else None

    def node_step(
        self, segments: list[Segment], prefill_tokens: Mapping[int, torch.Tensor], advance: tuple[int, ...] | None,
    ) -> SubmoduleStep:
        state = {
            KV: ArrayStep(advance=advance), INDEX_KEYS: ArrayStep(), KV_LOOP_SWA: ArrayStep(),
            SAMPLER: SampleStep(prompt_tokens=prefill_tokens),
        }
        if self._drafts:
            # a sampler that verifies takes no repetition penalty, so it counts no prompt
            state |= {MTP_SEED: ArrayStep(), SAMPLER: SampleStep(apply_penalty=False)}
        return SubmoduleStep(segments=segments, state=state)

    def declare_step(
        self, graph_walk: str, request_ids: list[str], inputs: list[ARNodeInputs],
        per_request_info: Mapping[int, CurrentForwardPassInfo] | None = None, **kwargs: Any,
    ) -> SubmoduleStep:
        if self._drafts and graph_walk == self.DECODE_WALK:
            return SubmoduleStep(
                segments=[Segment(request_id=rid, label="main", span=self._drafts + 1) for rid in request_ids],
                # the index keys sit on KV's pages, whose settle takes theirs back too
                state={**{pool: ArrayStep(verify=True) for pool in (KV, INDEX_KEYS, KV_LOOP_SWA)},
                       MTP_SEED: ArrayStep(), SAMPLER: SampleStep(apply_penalty=False)},
            )
        step = super().declare_step(graph_walk, request_ids, inputs, per_request_info, **kwargs)
        step = dataclasses.replace(step, cg_key_info=self._capture_key(graph_walk, inputs))
        if not all(inp.is_final_chunk for inp in inputs):
            # a chunk before its prompt's last samples a token nothing takes, which leaves the sampler as it was
            kept = frozenset(rid for rid, inp in zip(request_ids, inputs, strict=True) if inp.is_final_chunk)
            step.state[SAMPLER] = dataclasses.replace(step.state[SAMPLER], kept_rows=kept)
        return step

    def preprocess(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, inputs: list[ARNodeInputs],
    ) -> dict[str, torch.Tensor | Any]:
        out = super().preprocess(graph_walk, engine_inputs, inputs)
        media = graph_walk in self._media_walks
        if media:
            out[MROPE_IDS] = mrope_position_ids(positions(self.kv), inputs)
        if not self._drafts or graph_walk == self.DECODE_WALK:
            return out
        if media:
            out[MTP_MROPE_IDS] = self._next_positions(engine_inputs, inputs, out[MROPE_IDS])
        if self._capture_key(graph_walk, inputs) == CHUNK:
            # an input of these captures, whether or not a row brings one
            out[MTP_NEXT] = inputs[0].input_ids.new_full((len(inputs),), SAMPLED)
        # another step whose rows all end their prompts has no such input
        for name, absent in (
            (MTP_NEXT, lambda like: torch.full_like(like, SAMPLED)), (MTP_NEXT_MEDIA, torch.zeros_like),
        ):
            given = [inp.kwargs[name] for inp in inputs if name in inp.kwargs]
            if given:
                out[name] = torch.cat([inp.kwargs.get(name, absent(given[0])) for inp in inputs])
        return out

    def _next_positions(
        self, engine_inputs: ModelInputsFromEngine, inputs: list[ARNodeInputs], ids: torch.Tensor,
    ) -> torch.Tensor:
        """A media step's ``ids`` ``[3, tokens]`` moved on by one token: each row's last takes the next chunk's first
        position, or the sampled token's, which is one past the prompt on every axis."""
        parts, offset = [], 0
        for rid, inp in zip(engine_inputs.request_ids, inputs, strict=True):
            if not inp.input_seq_len:
                continue    # a replay's padding row, which holds no token to move on
            end = offset + inp.input_seq_len
            after = inp.kwargs.get(MTP_MROPE_IDS)
            if after is None:
                advance = inp.input_seq_len if inp.resource_step_info is None else inp.resource_step_info
                after = ids.new_full((3, 1), self.next_position(rid) + advance)
            parts += [ids[:, offset + 1:end], after.to(ids)]
            offset = end
        return torch.cat(parts, dim=1)

    def decoder_kwargs(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, num_tokens: int, **tensors: torch.Tensor,
    ) -> dict[str, Any]:
        ids = tensors.get(MROPE_IDS)
        # a text step's three axes advance together: the planned positions, a slice of the slot's buffer when captured
        kwargs = {"position_ids": positions(self.kv)[:num_tokens] if ids is None else ids}
        if self.prune_prompt_rows and graph_walk != self.DECODE_WALK:
            kwargs["rows"] = self._last_rows(num_tokens, kwargs["position_ids"].device)
        return kwargs

    def _last_rows(self, num_tokens: int, device: torch.device) -> torch.Tensor:
        """Each request's last row of a prompt step."""
        return at_last_token(self.kv, torch.arange(num_tokens, device=device))

    def last_token_hidden(self, engine_inputs: ModelInputsFromEngine, hidden: torch.Tensor) -> torch.Tensor:
        # pruned, the stack returned those rows alone (`decoder_kwargs`)
        return hidden if self.prune_prompt_rows else super().last_token_hidden(engine_inputs, hidden)

    # -- MTP --------------------------------------------------------------
    # The MTP layer's row p pairs the stack's output at p with the token at p + 1, at that token's position, and keeps
    # its latents and index key at entry p, so it shares the stack's pages and settles with them.

    def _forward(
        self, graph_walk: str, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor | None = None,
        **tensors: torch.Tensor,
    ) -> torch.Tensor:
        """A prompt step under MTP: the stack, the reply's first token, and the MTP layer over the prompt's rows, whose
        output at each one's last seeds the first verify step. A chunk that ends short of its prompt leaves a seed that
        the one after it writes again."""
        if not self._drafts:
            return super()._forward(graph_walk, engine_inputs, input_ids, **tensors)
        if graph_walk == self.DECODE_WALK:
            raise RuntimeError(f"{type(self).__name__}: a verify step runs batched (`forward_batched`)")
        lm, num_tokens = self.model, input_ids.shape[0]
        next_ids, next_media = tensors.pop(MTP_NEXT, None), tensors.pop(MTP_NEXT_MEDIA, None)
        after = tensors.pop(MTP_MROPE_IDS, None)
        embeds = self._embed_inputs(input_ids, tensors)
        # copied before the stack, whose fused norms sum into the rows it starts on
        following = shifted(embeds)
        position_ids = self.decoder_kwargs(graph_walk, engine_inputs, num_tokens, **tensors)["position_ids"]
        hidden = lm(embeds, position_ids=position_ids)
        last = self._last_rows(num_tokens, input_ids.device)
        new_tokens = sample(self.sampler, lm.logits(hidden.index_select(0, last)))
        paired = lm.embed(new_tokens if next_ids is None else torch.where(next_ids >= 0, next_ids, new_tokens))
        if next_media is not None:
            paired = torch.where((next_ids == MEDIA)[:, None], next_media.to(paired.dtype), paired)
        after = position_ids + 1 if after is None else after
        self._seed(lm.mtp(
            pair_last(following, last, paired), hidden, after, lm.model.rotary_emb(after), keep=last))
        return new_tokens

    def _verify(
        self, engine_inputs: ModelInputsFromEngine, input_ids: torch.Tensor, **tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A verify step from each row's anchor, ``input_ids``, the last token it emitted: the drafts, the stack over
        the anchor and them, the sampler's verdict, and the MTP layer over the block with the verdict's tokens, whose
        output at the last kept row seeds the next step. Both pools keep what the verdict does, the MTP layer's entries
        too. They settle before it runs: the next step's admit waits for the counts, and is planned while it does.
        Returns the tokens ``[n, k + 1]`` and the drafts accepted ``[n]``."""
        lm, block, n = self.model, self._drafts + 1, input_ids.shape[0]
        position_ids = positions(self.kv)[:n * block]
        after = position_ids + 1
        ropes = lm.model.rotary_emb(after)
        drafts = self._propose(self.seed.read(0).fields, after, ropes)
        ids = torch.cat([input_ids[:, None], drafts], dim=1).view(-1)
        hidden = lm(lm.embed(ids), position_ids=position_ids)
        tokens, accepted = verify(self.sampler, lm.logits(hidden), drafts)
        kept = accepted + 1
        settle(self.kv_loop_swa, kept)
        settle(self.kv, kept)
        at = torch.arange(n, device=accepted.device) * block + accepted
        self._seed(lm.mtp(lm.embed(tokens.reshape(-1)), hidden, after, ropes, keep=at))
        return tokens, accepted

    def _propose(
        self, seed: Mapping[str, torch.Tensor], after: torch.Tensor, ropes: StepRopes,
    ) -> torch.Tensor:
        """The step's drafts, ``[n, k]``: the seed's, then one a pass of the MTP layer at its own row of the block, on
        the last pass's output and the draft it made. ``after`` and ``ropes`` are the block's, flat."""
        lm, block = self.model, self._drafts + 1
        hidden, drafts = seed["hidden"], [seed["draft"]]
        after, (cos, sin) = after.view(-1, block), (table.view(-1, block, table.shape[-1]) for table in ropes[:2])
        latents: dict[str, torch.Tensor] = {}
        for row in range(self._drafts - 1):
            hidden = lm.mtp.forward_block_row(
                lm.embed(drafts[-1]), hidden, after[:, row], (cos[:, row], sin[:, row]), row, block, latents)
            drafts.append(lm.logits(hidden).argmax(-1))
        return torch.stack(drafts, dim=1)

    def _seed(self, hidden: torch.Tensor) -> None:
        """The next verify step's seed: the MTP layer's output ``hidden`` at the anchor, and the first draft off it."""
        self.seed.write(0, hidden=hidden, draft=self.model.logits(hidden).argmax(-1))
