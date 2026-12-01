"""Google's Gemma 4: 31B dense and 26B-A4B MoE, text and images in, text out.

An ``LLM`` node on the multimodal decoder scaffold behind the ``vision_encoder``
node: text-only prompts prefill on ``prefill_text``, a prompt with images on
``prefill_vision`` (the tower, then the LLM over the whole prompt as one row),
then decode loops. The sliding and global layers keep their K/V in two arrays
(see ``config``). On the sliding layers an image's soft tokens see one another
(``use_bidirectional_attention: "vision"``); the global layers stay causal.
Audio, video, and E2B/E4B's per-layer embeddings, aren't served yet.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import torch
from jinja2 import TemplateError
from transformers import AutoTokenizer

from mstar.engine.state import (
    Array,
    Attend,
    Block,
    BlockWindow,
    Causal,
    KVEntry,
    Positions,
    Read,
    Rope,
    Sampler,
    Window,
)
from mstar.model.base import KVLabel, ProcessPromptOutput, TensorAndMetadata
from mstar.model.gemma4.config import (
    GLOBAL_ATTN,
    GLOBAL_KV,
    KV_CACHE,
    SAMPLER,
    SLIDING_ATTN,
    SLIDING_IMAGE_ATTN,
    VISION_ATTN,
    VISION_TOKENS,
    Gemma4Config,
    image_encoder,
)
from mstar.model.keys import MIXED, PREFILL_TEXT
from mstar.model.media_limits import read_image
from mstar.model.multimodal import PromptPart, as_uint8_chw, media_walk_names, messages_from_parts
from mstar.model.multimodal_decoder import MIXED_SPLIT, DeclaredDecoderModel, MediaIntake, PreparedMedia
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.utils.fast_tokenize import encode_ids

logger = logging.getLogger(__name__)


class Gemma4Model(DeclaredDecoderModel):
    NAME = "Gemma 4"
    METADATA_FILES = (
        "config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
    )

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, **kwargs: Any):
        super().__init__(model_path_hf, cache_dir)
        self.config = Gemma4Config.from_hf(self.local_dir)
        # a chat turn also ends on the ids generation_config.json lists
        generation = Path(self.local_dir) / "generation_config.json"
        if generation.exists():
            eos = json.loads(generation.read_text()).get("eos_token_id") or ()
            eos = (eos,) if isinstance(eos, int) else tuple(eos)
            ids = tuple(dict.fromkeys((*self.config.stop_token_ids, *eos)))
            self.config = dataclasses.replace(self.config, stop_token_ids=ids)
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_dir, cache_dir=cache_dir)
        # The chat template writes each image as one <|image|>, which intake expands to the image's soft tokens
        # between <|image> and <image|>, as the processor's `replace_image_token` does.
        c = self.config
        if c.vision is not None and None not in (c.image_token_id, c.boi_token_id, c.eoi_token_id):
            self.media = (MediaIntake(
                "image", image_encoder(), c.image_token_id, self._image_intake,
                sentinels=(c.boi_token_id, c.eoi_token_id),
            ),)
        self._image_processor = None

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        t, v = self.config.text, self.config.vision
        # Gemma 4 attends at scale 1: its q and k norms carry the scale
        attend = Attend(q_heads=t.num_attention_heads, scale=1.0)
        sliding = {SLIDING_ATTN: Read(mask=Window(t.sliding_window), op=attend)}
        images = frozenset(media_walk_names(self.encoders))
        if images and t.use_bidirectional_attention == "vision":
            # On an image prompt's walk an image's soft tokens also see one another, within the window (transformers'
            # AND(window, OR(causal, same image))); the walk doesn't chunk, so each image lies in one step. One
            # resource runs both reads.
            sliding = {
                SLIDING_ATTN: Read(mask=Window(t.sliding_window), op=attend, walks={PREFILL_TEXT, "decode"}),
                SLIDING_IMAGE_ATTN: Read(mask=BlockWindow(t.sliding_window), op=attend, walks=images),
            }
        state: list[Array | Sampler] = [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=t.sliding_layers,
                entry=KVEntry(heads=t.num_key_value_heads, head_dim=t.head_dim),
                max_len=t.max_position_embeddings,
                # The reference rounds cos/sin to the activations' dtype, as this table does. It also
                # rounds each product before the add, which the rope kernel's fp32 rotation doesn't:
                # a rounding-level difference, like the fused residual add + norm's.
                positions=Positions(rope=Rope(theta=t.sliding_rope_theta, table_dtype=torch.bfloat16)),
                reads=sliding,
            ),
            # rotated in the forward (`ProportionalRope`), at the sliding array's positions; causal on every walk
            Array(
                GLOBAL_KV, nodes={"LLM"}, layers=t.global_layers,
                entry=KVEntry(heads=t.num_global_key_value_heads, head_dim=t.global_head_dim),
                max_len=t.max_position_embeddings,
                reads={GLOBAL_ATTN: Read(mask=Causal(), op=attend)},
            ),
            Sampler(
                SAMPLER, nodes={"LLM"}, vocab_size=t.vocab_size, penalty=True,
                min_p=self._sampler_spec(t.vocab_size).enable_min_p,
            ),
        ]
        if self.media:
            # the tower attends within each image, at scale 1 (its q and k norms carry the scale)
            state.append(Array(
                VISION_TOKENS, nodes={"vision_encoder"}, layers=frozenset(range(v.num_hidden_layers)),
                entry=KVEntry(heads=v.num_key_value_heads, head_dim=v.head_dim), max_len=0,
                reads={VISION_ATTN: Read(mask=Block(), op=Attend(q_heads=v.num_attention_heads, scale=1.0))},
            ))
        return state

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        settings = {SLIDING_ATTN: {"splits": (MIXED_SPLIT,)}, GLOBAL_ATTN: {"splits": (MIXED_SPLIT,)}}
        if self.media:
            # Segments a replay of the tower's block loop plans, one an image: an image fills most of its 2,520
            # patches, so the top bucket holds four, and a step of more runs its requests one at a time.
            settings[VISION_ATTN] = {"max_segments_per_step": 16}
        return settings

    def rebuild_policies(self) -> dict[str, RebuildPolicy]:
        # not yet dropped: no drop and rebuild has run through these two pools
        return {}

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        from mstar.model.gemma4.submodules import LLMSubmodule

        budget = LLMSubmodule.MAX_BATCH_TOKENS
        # an image prompt's walk isn't chunked: its blocks are each step's (`BlockWindow`)
        return {"LLM": (
            ChunkingPolicy(walks=(PREFILL_TEXT,), chunkable=True, max_batch_tokens=budget),
            # carries the budget for the steps that mix a chunk with decode rows
            ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget),
        )}

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # No prefix keys: a pool that keeps a sliding window doesn't prefix cache yet, and
        # the global pool alone can't skip a prefix the sliding layers recompute.
        label = {"main": KVLabel(growth=(("decode", self.DECODE_LOOP),))}
        return {KV_CACHE: label, GLOBAL_KV: label}

    def process_prompt(self, *args: Any, **kwargs: Any) -> ProcessPromptOutput:
        out = super().process_prompt(*args, **kwargs)
        layout = out.metadata["state_layout"]
        # every step writes both arrays alike
        layout[GLOBAL_KV] = layout[KV_CACHE]
        out.metadata.pop("keyed_spans", None)
        return out

    # -----------------------------------------------------------------------
    # I/O
    # -----------------------------------------------------------------------

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        template_kwargs = {}
        enable_thinking = kwargs.get("enable_thinking")
        if enable_thinking is not None:
            if not isinstance(enable_thinking, bool):
                raise ValueError(f"enable_thinking must be a boolean; got {enable_thinking!r}")
            template_kwargs["enable_thinking"] = enable_thinking
        try:
            text = self.tokenizer.apply_chat_template(
                messages_from_parts(parts), tokenize=False, add_generation_prompt=True, **template_kwargs,
            )
        except TemplateError as exc:
            raise ValueError(f"Gemma 4's chat template refused the chat: {exc}") from exc
        return torch.tensor(encode_ids(self.tokenizer, text), dtype=torch.long)

    @property
    def image_processor(self):
        """The checkpoint's ``Gemma4ImageProcessor``, loaded on the first image."""
        if self._image_processor is None:
            from transformers import AutoImageProcessor

            self._image_processor = AutoImageProcessor.from_pretrained(self.local_dir, cache_dir=self.cache_dir)
        return self._image_processor

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        """The decoded RGB image as uint8 ``(3, H, W)``, which the processor rescales itself; the base class's
        floats would be rescaled twice."""
        return TensorAndMetadata(read_image(filepath, rgb=True).to(device))

    def _image_intake(self, image: torch.Tensor, metadata: dict) -> PreparedMedia:
        from mstar.model.gemma4.vision_node import prepare_image

        return prepare_image(as_uint8_chw(image), self.image_processor, self.config.vision.pooling_kernel_size)

    # -----------------------------------------------------------------------
    # Submodules
    # -----------------------------------------------------------------------

    def _create_submodule(self, node_name: str, device: str, dtype: torch.dtype, tp_group) -> NodeSubmodule | None:
        if node_name not in ("LLM", "vision_encoder"):
            return None
        if dtype != torch.bfloat16:
            # the sliding RoPE table rounds to bf16, as the reference's cos/sin do (`declare_state`)
            raise NotImplementedError(f"Gemma 4 runs in bfloat16, not {dtype}")
        if node_name == "vision_encoder":
            return self._create_vision_encoder(device, dtype)
        from mstar.model.gemma4.components.language_model import Gemma4ForCausalLM
        from mstar.model.gemma4.submodules import LLMSubmodule
        from mstar.model.gemma4.weight_loader import load_text_weights

        text = self.config.text
        model = self._build(lambda: Gemma4ForCausalLM(text, tp_group), dtype, device)
        load_text_weights(model, self._resolve_weights(), text, device=device)
        model.requires_grad_(False).eval()
        logger.info("Loaded the Gemma 4 LLM onto %s", device)
        return LLMSubmodule(model, self.config, self.encoders)

    def _create_vision_encoder(self, device: str, dtype: torch.dtype) -> NodeSubmodule:
        from mstar.model.gemma4.components.vision import Gemma4VisionTower
        from mstar.model.gemma4.vision_node import VisionEncoderSubmodule
        from mstar.model.gemma4.weight_loader import load_vision_weights

        if not self.media:
            raise ValueError(
                f"{self.model_path_hf} has no vision tower, but the deployment asked for a vision_encoder node; "
                "drop it from `node_groups`"
            )
        vision = self.config.vision
        tower = self._build(lambda: Gemma4VisionTower(vision, self.config.hidden_size), dtype, device)
        load_vision_weights(tower, self._resolve_weights(), device=device)
        tower.requires_grad_(False).eval()
        logger.info("Loaded the Gemma 4 vision tower onto %s", device)
        return VisionEncoderSubmodule(tower, vision, self.encoder("vision_encoder").output)
