"""GlmLoopModel: Model implementation for GLM-5.4 (text, image and video in, text out)."""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import FINAL_PREFILL
from mstar.engine.precision import NodePrecision
from mstar.engine.state import (
    PREFILL_CHUNK_TOKENS,
    Array,
    Attend,
    Block,
    Causal,
    Entry,
    KVEntry,
    LatentAttend,
    LatentEntry,
    Layout,
    Positions,
    Read,
    Sampler,
    SampleSettings,
    Selected,
    Span,
    TensorType,
    TopK,
    Value,
    Window,
)
from mstar.graph.base import GraphSection, TensorPointerInfo
from mstar.model.base import KVLabel, Model, ProcessPromptOutput, PromptTooLongError, WalkStep
from mstar.model.components.glm_media import VISION, VISION_WALK, GlmMediaIntake, media_spans
from mstar.model.components.request_kwargs import SAMPLING_KEYS, generation_config_dir, sampling_defaults
from mstar.model.glm52.config import KERNELS
from mstar.model.glm_loop.config import (
    ATTN,
    BLOCK_SCALED,
    INDEX_KEYS,
    KV,
    KV_LOOP_SWA,
    LOOP_ATTN,
    MTP_SEED,
    PROMPT_LEN,
    SAMPLER,
    TOPK,
    VISION_TOKENS,
    GlmLoopModelConfig,
    GlmLoopVisionConfig,
    quantization_from_hf,
)
from mstar.model.keys import MIXED, PREFILL_TEXT, VISION_ATTN
from mstar.model.multimodal import (
    MEDIA_LAYOUT,
    TEXT,
    BytePatchNormalizer,
    GlmPrompt,
    media_layout,
    media_walks,
)
from mstar.model.multimodal_decoder import MediaPrompt, media_intake
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.model.utils import (
    ByteLevelTextOutput,
    capture_ladder,
    check_kv_pools_fit,
    load_snapshot_tokenizer,
    mtp_output_room,
    process_weights_after_loading,
    refuse_past_mtp_room,
    resolve_checkpoint,
)
from mstar.utils.generation_kwargs import normalize_generation_kwargs

logger = logging.getLogger(__name__)

# The quantized checkpoint formats the loader reads itself (`quantization_from_hf`): block fp8, MXFP8, and ModelOpt's
# NVFP4 experts
QUANT_METHODS = ("fp8", "mxfp8", "modelopt_mixed")
# what zai-org/GLM-5.4's generation_config.json declares, for a checkpoint whose file is not at hand
DEFAULT_SAMPLING = MappingProxyType({"temperature": 1.0, "top_p": 0.95})
# the serving window where the deployment names none
DEFAULT_MAX_SEQ_LEN = 8192


class GlmLoopModel(GlmMediaIntake, GlmPrompt, ByteLevelTextOutput, Model):
    """GLM-5.4: a 754B looped MoE causal LM (MLA + DSA, 78 layers run as 106), text, image and video in / text out.

    A text prompt prefills on ``prefill``. With ``vision: true``, a prompt with images or videos runs
    ``prefill_vision``: the ``vision_encoder`` node encodes every attachment, and the LLM prefills the whole prompt with
    the tower's rows in place of its ``<|image|>`` pads. Both prefill in chunks (`get_chunking_policies`).
    """

    NAME = "GLM-5.4"
    DECODE_LOOP = "decode_loop"
    INTERNAL_KWARGS = (PROMPT_LEN, MEDIA_LAYOUT)
    # the conductor builds the fused-MoE align op before spawning the workers
    prebuild_fused_moe = True
    # read only by process_prompt's template, and kept off the conductor's wire,
    # which cannot carry every number a tool schema may hold (2**64)
    PREPROCESS_ONLY_KWARGS = ("messages", "tools", "chat_template_kwargs", "reply_prefix")
    # the checkpoint's sampling defaults, under whatever a request sets (set by
    # `__init__`; a model built without it takes the published recipe)
    sampling_defaults: Mapping[str, object] = DEFAULT_SAMPLING
    # the ViT, whose image and video intakes `GlmMediaIntake` makes; None serves text only
    vision_config: GlmLoopVisionConfig | None = None

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, **kwargs):
        self.cache_dir = cache_dir
        self.model_path_hf = kwargs.get("checkpoint_path") or model_path_hf
        self._config_variant = kwargs.get("config_variant", "full")
        if self._config_variant not in ("full", "reduced", "reduced_fp8"):
            raise ValueError(f"config_variant must be full, reduced or reduced_fp8, got {self._config_variant!r}")
        full = self._config_variant == "full"
        hf_config = self._checkpoint_json() if full else None
        if not full:
            self.config = getattr(GlmLoopModelConfig, self._config_variant)()
        else:
            self.config = GlmLoopModelConfig() if hf_config is None else GlmLoopModelConfig.from_hf_config(hf_config)
            self.config.max_seq_len = DEFAULT_MAX_SEQ_LEN
        self._read_serving_kwargs(kwargs)
        # "byte" maps UTF-8 bytes to token ids for reduced serve (no HF IO).
        self._tokenizer_mode = kwargs.get("tokenizer_mode", "hf")
        self._tokenizer = None
        self._submodule_cache: dict[str, NodeSubmodule | None] = {}
        self.sampling_defaults = sampling_defaults(
            generation_config_dir(self.model_path_hf, cache_dir), DEFAULT_SAMPLING)
        vision = kwargs.get("vision", False)
        if not isinstance(vision, bool):
            raise ValueError(f"vision must be true or false, got {vision!r}")
        if vision:
            if not full:
                self.vision_config = GlmLoopVisionConfig.reduced(self.config.hidden_size)
            else:
                self.vision_config = GlmLoopVisionConfig() if hf_config is None else (
                    GlmLoopVisionConfig.from_hf_config(hf_config))
                if self.vision_config is None:
                    raise ValueError(f"{self.model_path_hf}/config.json has no vision_config; serve with vision: false")
        self._init_media_intake(kwargs)

    def _read_serving_kwargs(self, kwargs: dict) -> None:
        """The deployment's ``model_kwargs`` that change how the text model is served."""
        cfg = self.config
        if kwargs.get("dsa_long_context", True) is not True:
            raise ValueError("GLM-5.4 always serves through its DSA: drop dsa_long_context")
        if "max_seq_len" in kwargs:
            n = kwargs["max_seq_len"]
            if isinstance(n, bool) or not isinstance(n, int) or not 2 < n <= cfg.max_position_embeddings:
                raise ValueError(f"max_seq_len must be an integer from 3 to {cfg.max_position_embeddings}, got {n!r}")
            cfg.max_seq_len = n
        if "kernels" in kwargs:
            if kwargs["kernels"] not in KERNELS:
                raise ValueError(f"kernels must be one of {KERNELS}, got {kwargs['kernels']!r}")
            cfg.kernels = kwargs["kernels"]
        if "graph_compile" in kwargs:
            # bool("false") is True
            if not isinstance(kwargs["graph_compile"], bool):
                raise ValueError(f"graph_compile must be true or false, got {kwargs['graph_compile']!r}")
            cfg.graph_compile = kwargs["graph_compile"]
        if "prefill_capture_batch_sizes" in kwargs:
            cfg.prefill_capture_batch_sizes = capture_ladder(
                "prefill_capture_batch_sizes", kwargs["prefill_capture_batch_sizes"])
        k = kwargs.get("mtp_num_draft_tokens", 0)
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"mtp_num_draft_tokens must be an integer, 0 (off) or more, got {k!r}")
        if k and cfg.num_nextn_predict_layers != 1:
            raise ValueError(f"mtp_num_draft_tokens={k} drafts with the checkpoint's one MTP layer, and it has "
                             f"{cfg.num_nextn_predict_layers}")
        cfg.mtp_num_draft_tokens = k
        if cfg.max_prompt_tokens < 1:
            # two verify blocks of k + 1 entries stay free under the window
            raise ValueError(f"mtp_num_draft_tokens={k} leaves no room for a prompt in the {cfg.max_seq_len}-token "
                             "window")

    def _checkpoint_json(self) -> dict | None:
        """A local checkpoint's config.json."""
        config_json = Path(self.model_path_hf or "") / "config.json"
        if not (self.model_path_hf and config_json.is_file()):
            return None
        return json.loads(config_json.read_text())

    @property
    def tokenizer(self):
        # loaded on first use, so byte mode never touches HF
        if self._tokenizer is None:
            self._tokenizer = load_snapshot_tokenizer(self.model_path_hf, self.cache_dir)
        return self._tokenizer

    # -------------------------------------------------------------------
    # Model ABC: state
    # -------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        cfg, nodes, k = self.config, frozenset({"LLM"}), self.config.mtp_num_draft_tokens
        # the LLM runs outside autocast, so its arrays name the trunk's dtype
        entry = LatentEntry(rank=cfg.kv_lora_rank, rope_dim=cfg.qk_rope_head_dim, dtype=cfg.dtype)
        op = LatentAttend(q_heads=cfg.num_attention_heads, scale=cfg.softmax_scale)
        state = [
            # Every physical layer's first pass, and the MTP layer's where the model drafts. A loop layer's second pass
            # reads its rows here again. The layers rotate by 3D mRoPE themselves, so the array only counts positions.
            # Under MTP a decode step adds k + 1 entries to each pool and takes back those the sampler doesn't keep.
            Array(KV, nodes=nodes, layers=frozenset(cfg.latent_layer_ids), entry=entry, max_len=cfg.max_seq_len,
                  verify_span=k + 1, reads={ATTN: Read(mask=Selected(of=INDEX_KEYS), op=op)}, positions=Positions()),
            # an index key a token for each layer with an indexer, on KV's pages; no second pass writes one
            Array(INDEX_KEYS, nodes=nodes, layers=cfg.index_layer_ids, max_len=cfg.max_seq_len, verify_span=k + 1,
                  entry=Entry({"k": TensorType((cfg.index_head_dim,), dtype=cfg.dtype)}),
                  reads={TOPK: Read(mask=Causal(), op=TopK(count=cfg.index_topk, heads=cfg.index_n_heads))}),
            # the loop layers' second pass, of which a query reaches the newest loop_swa_window entries
            Array(KV_LOOP_SWA, nodes=nodes, layers=frozenset(cfg.loop_layer_ids), entry=entry, max_len=cfg.max_seq_len,
                  verify_span=k + 1, reads={LOOP_ATTN: Read(mask=Window(cfg.loop_swa_window), op=op)}),
            # min-p only where the checkpoint defaults it; elsewhere a request's min_p > 0 is refused at admission. A
            # sampler that verifies takes no repetition penalty.
            Sampler(SAMPLER, nodes=nodes, vocab_size=cfg.vocab_size, penalty=not k, verify=k,
                    min_p=bool(self.sampling_defaults.get("min_p"))),
        ]
        if k:
            state.append(Value(MTP_SEED, nodes=nodes, layers=frozenset({0}), entry=Entry({
                "hidden": TensorType((cfg.hidden_size,), dtype=cfg.dtype), "draft": TensorType((), dtype=torch.long),
            })))
        v = self.vision_config
        if v is not None:
            # The tower's keys and values within one step, each image and frame group a segment that sees itself
            # alone. Built bf16 (`_create_vision_submodule`) and run without autocast, so its entries name bf16.
            state.append(Array(
                VISION_TOKENS, nodes={VISION.node}, layers=frozenset(range(v.depth)),
                entry=KVEntry(heads=v.num_heads, head_dim=v.head_dim, dtype=torch.bfloat16), max_len=0,
                reads={VISION_ATTN: Read(mask=Block(), op=Attend(q_heads=v.num_heads))},
            ))
        return state

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        settings = {}
        if self.config.mtp_num_draft_tokens:
            # a request's draft seed sits beside its KV, so the seeds hold every request the pool can
            settings[MTP_SEED] = {"max_slots_of": KV}
        if self.vision_config is not None:
            from mstar.model.components.glm_vision import GlmVisionEncoderSubmodule

            segments = GlmVisionEncoderSubmodule.max_segments(self.vision_config)
            settings[VISION_ATTN] = {"max_segments_per_step": segments}
        return settings

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        # a longer prompt prefills in chunks, its latents and index keys landing before the next reads them
        from mstar.model.glm_loop.submodules import GlmLoopLLMSubmodule

        def prompts(walk: str, tokens: int) -> ChunkingPolicy:
            return ChunkingPolicy(walks=(walk,), chunkable=True, max_batch_tokens=tokens)

        media = () if self.vision_config is None else (prompts(VISION_WALK, PREFILL_CHUNK_TOKENS),)
        # decode rows wait for all of a text chunk, whether they share its step or, under MTP, run in the next one
        if self.config.mtp_num_draft_tokens:
            return {"LLM": (prompts("prefill", GlmLoopLLMSubmodule.MTP_PROMPT_TOKENS), *media)}
        budget = GlmLoopLLMSubmodule.MAX_MIXED_TOKENS
        mixed = (ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget),)
        return {"LLM": (prompts("prefill", budget), *mixed, *media)}

    def get_combined_graph_walks(self) -> dict[str, dict[str, set[str]]]:
        # a verify step's rows are blocks the token cut reads, so with MTP no prompt joins one
        return {} if self.config.mtp_num_draft_tokens else {"LLM": {MIXED: {"prefill", "decode"}}}

    def get_capture_labels(self) -> dict[str, set[str]]:
        from mstar.model.glm_loop.submodules import CHUNK

        return {"LLM": {CHUNK}}

    def validate_config_yaml(self, config: dict, config_path: str) -> None:
        super().validate_config_yaml(config, config_path)
        check_kv_pools_fit(self, config, config_path, logger)

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # No prefix keys on either pool: a hit on KV's pages would skip tokens whose second-pass latents KV_LOOP_SWA
        # has let go of.
        label = KVLabel(growth=(("decode", self.DECODE_LOOP),))
        return {KV: {"main": label}, KV_LOOP_SWA: {"main": label}}

    # -------------------------------------------------------------------
    # Model ABC: graph walks
    # -------------------------------------------------------------------

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        walks = media_walks(self.max_decode_steps(), () if self.vision_config is None else (VISION,))
        # the DSA resource scores a captured walk of this name over the step's own keys
        walks["prefill"] = walks.pop(PREFILL_TEXT)
        return walks

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        layout = model_kwargs.get(MEDIA_LAYOUT) or {}
        if layout.get("output"):
            prefill = WalkStep(VISION_WALK, step_metadata={MEDIA_LAYOUT: layout, FINAL_PREFILL: True})
        elif any(input_signals.get(name) for name in VISION.inputs):
            # a text prefill would drop them; process_prompt always sets the layout, so a 500
            raise RuntimeError(f"{self.NAME} got {list(VISION.inputs)} with no media layout to place them by")
        else:
            prefill = WalkStep("prefill", step_metadata={FINAL_PREFILL: True})
        return [prefill, WalkStep("decode", bind={"text_inputs": "new_token"})]

    # -------------------------------------------------------------------
    # Model ABC: prompt processing
    # -------------------------------------------------------------------

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        tensors: NameToTensorList | None = None,
        **kwargs,
    ) -> NameToTensorList | ProcessPromptOutput:
        has_media = any(m != TEXT for m in input_modalities)
        if prompt is None and not has_media:
            # here, where it reaches the client as a 400, not in the conductor, where the request would hang
            raise ValueError(f"{self.NAME} got a request with no text and no attachments; send a prompt")
        # the conductor reads these kwargs; read here first, a bad one is the client's 400 before any work
        kwargs = normalize_generation_kwargs(kwargs)
        self.get_request_resource_configs([], [], kwargs)
        self.get_max_output_tokens(**kwargs)
        prompt_in = None
        if has_media:
            if not self.media:
                # the data worker refuses attachments first (`max_input_files`)
                raise ValueError(f"{self.NAME} is served text only here (vision: false); send text")
            prompt_in = media_intake(
                self.NAME, self.media, lambda parts, raw: self._media_prompt_ids(parts, raw, kwargs),
                prompt, input_modalities, tensors, kwargs.get("prompt_parts"), kwargs.get("input_metadata"),
            )
            input_ids = prompt_in.pads.ids
        else:
            input_ids = self.glm_prompt_ids(prompt, kwargs.get("prompt_parts"), kwargs)
        n, limit = input_ids.numel(), self.prompt_limit()
        if n > limit:
            media = "" if prompt_in is None else (
                f", {sum(prompt_in.pads.tokens)} of them image and video pads; send fewer or smaller images or a "
                "shorter video, or serve with a lower max_image_tokens or max_video_tokens")
            raise PromptTooLongError(f"prompt is {n} tokens; {self.NAME} is served with at most {limit}{media}")
        block = self.config.mtp_num_draft_tokens + 1
        if block > 1:
            # decode ends two blocks short of the window, so a max_tokens past that is refused here, not cut short
            refuse_past_mtp_room(self.NAME, kwargs.get("max_output_tokens"), self.context_limit(), block, n)
        if prompt_in is not None:
            return self._media_prompt_output(prompt_in, tensors)
        return ProcessPromptOutput(
            {"text_inputs": [input_ids.to(torch.long)]},
            {"state_layout": self._state_layout((Span("ids", "prefill", n, n, "text_inputs"),)), PROMPT_LEN: n},
        )

    def _state_layout(self, spans: tuple[Span, ...]) -> dict[str, dict[str, Layout]]:
        """What a prompt of ``spans`` and its reply write to each pool: the same entries on every pass. The array keeps
        its window of the second one's."""
        growth = ((self.DECODE_LOOP, 1),)
        # KV_LOOP_SWA counts entries and no positions
        entries = tuple(span._replace(advance=span.length) for span in spans)
        layouts = {
            KV: {"main": Layout(spans=spans, growth=growth)},
            KV_LOOP_SWA: {"main": Layout(spans=entries, growth=growth)},
        }
        if self.config.mtp_num_draft_tokens:
            layouts[MTP_SEED] = {"main": Layout()}
        return layouts

    def _media_prompt_output(self, prompt_in: MediaPrompt, tensors: NameToTensorList | None) -> ProcessPromptOutput:
        """A media prompt's ids, the tower's inputs and the ``MEDIA_LAYOUT`` that places its rows."""
        layout = media_layout(prompt_in.pads)
        n = int(prompt_in.pads.ids.numel())
        merge = self.vision_config.spatial_merge_size
        # a run holds one frame, and moves the mRoPE cursor by its grid's longer side
        spans = media_spans(layout, n, lambda tokens, grid: max(int(grid[1]), int(grid[2])) // merge)
        # the raw attachments are spent once prepared: don't hold them for the request's life
        spent = {f"{m.modality}_inputs": [] for m in self.media if (tensors or {}).get(f"{m.modality}_inputs")}
        return ProcessPromptOutput(
            {"text_inputs": [prompt_in.pads.ids.to(torch.long)], **spent, **prompt_in.inputs},
            {MEDIA_LAYOUT: layout, "state_layout": self._state_layout(spans), PROMPT_LEN: n},
        )

    def get_request_resource_configs(
        self, input_modalities: list[str], output_modalities: list[str], model_kwargs: dict,
    ) -> dict[str, SampleSettings]:
        del input_modalities, output_modalities
        model_kwargs = normalize_generation_kwargs(model_kwargs)
        params = {
            **self.sampling_defaults,
            **{k: model_kwargs[k] for k in SAMPLING_KEYS if k in model_kwargs},
        }
        return {SAMPLER: SampleSettings(**params)}

    def request_kwargs(self) -> frozenset[str]:
        return frozenset({"max_output_tokens", *SAMPLING_KEYS})

    def prompt_limit(self) -> int:
        """The longest prompt ``process_prompt`` takes."""
        return self.config.max_prompt_tokens

    def context_limit(self) -> int:
        """The entries a request may hold."""
        return self.config.max_seq_len

    def max_decode_steps(self) -> int:
        """Decode iterations a one-token prompt can run within the window; the conductor caps a longer prompt's loop
        at the room it leaves."""
        return self.context_limit() - 1

    def get_max_output_tokens(self, **model_kwargs):
        # A request that names none runs to the window, cut to its prompt's room by the conductor. Under MTP that room
        # is `mtp_output_room`, once process_prompt has measured the prompt.
        kwargs = normalize_generation_kwargs(model_kwargs)
        limit, block = self.context_limit(), self.config.mtp_num_draft_tokens + 1
        if block > 1 and PROMPT_LEN in kwargs:
            limit = mtp_output_room(limit, block, kwargs[PROMPT_LEN])
        return kwargs.get("max_output_tokens", limit)

    def postprocess(self, output: torch.Tensor, modality: str, **kwargs) -> bytes:
        if modality == "text":
            return super().postprocess(output, modality, **kwargs)
        raise ValueError(f"Unsupported modality for {self.NAME}: {modality!r}")

    # -------------------------------------------------------------------
    # Model ABC: sharding and loading
    # -------------------------------------------------------------------

    def get_default_sharding_config(self):
        from mstar.distributed.base import ShardingConfig

        return ShardingConfig(groups=[], tp_enabled_nodes={"LLM"}, shard_dim={})

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """The dtypes each node is built and loaded in (bf16, with the params the checkpoint stores fp32 re-widened),
        without autocast: the router, the indexer's norm and head weights and the mRoPE run in fp32 on purpose."""
        del node_name
        return NodePrecision(None)

    def get_submodule(
        self, node_name: str, device: str = "cpu", tp_group=None,
        precision: NodePrecision = NodePrecision(None),
    ) -> NodeSubmodule | None:
        if node_name not in self._submodule_cache:
            self._submodule_cache[node_name] = self._create_submodule(
                node_name, device, tp_group, precision.param_dtype or self.config.dtype)
        return self._submodule_cache[node_name]

    def _create_submodule(self, node_name: str, device: str, tp_group, dtype: torch.dtype) -> NodeSubmodule | None:
        if node_name not in ("LLM", VISION.node):
            return None
        source = resolve_checkpoint(self.model_path_hf, self.cache_dir)
        if source is None:
            logger.info("GlmLoopModel: no checkpoint resolved for node %r — dummy mode (None).", node_name)
            return None
        if node_name == VISION.node:
            return self._create_vision_submodule(source, device, dtype)

        from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM
        from mstar.model.glm_loop.components.moe import dense_from_bf16
        from mstar.model.glm_loop.submodules import GlmLoopLLMSubmodule
        from mstar.utils import low_row_gemm

        config_json = Path(source) / "config.json"
        if self.config.quantization_config is None and config_json.is_file():
            self.config.quantization_config = quantization_from_hf(
                json.loads(config_json.read_text()), self.config.n_routed_experts)
        formats = sorted({self.config.expert_format(i) for i in self.config.latent_layer_ids} - {None})
        # Collective over the TP group, before anything is built by it
        self.config.dense_bf16 = dense_from_bf16(
            [each for each in formats if each in BLOCK_SCALED], device, self.config.kernels, tp_group)
        with torch.device("meta"):
            language_model = GlmLoopForCausalLM(self.config, comm_group=tp_group)
        language_model = language_model.to(dtype)
        language_model.to_empty(device=device)
        self._load_checkpoint(language_model, source, device, tp_group)
        process_weights_after_loading(language_model, torch.device(device))
        language_model.eval()
        if self.config.tuned_kernels:
            low_row_gemm.take(language_model.decode_projections(), tp_group)
        if self.config.tuned_kernels and tp_group is not None and tp_group.world_size > 1:
            # Collective over the TP group; every rank builds the LLM here. It holds the longest step the model runs:
            # past it each layer reduces through NCCL and norms apart, four times the fused kernel's time at the 128
            # rows of 64 clients' verify step, and 1.4 times at 2,048.
            tp_group.init_allreduce_fusion(self.config.hidden_size, dtype, max_tokens=PREFILL_CHUNK_TOKENS)
        logger.info("Loaded GLM-5.4's text model onto %s (experts: %s, kernels: %s)", device, ", ".join(formats),
                    self.config.kernels)
        v = self.vision_config
        return GlmLoopLLMSubmodule(
            language_model, self.config, media=None if v is None else VISION,
            spatial_merge_size=2 if v is None else v.spatial_merge_size)

    def _load_checkpoint(self, language_model, source: str, device, tp_group) -> None:
        """Load the text model's weights, each TP rank reading its slices of the routed experts."""
        from mstar.model.glm_loop.weight_loader import build_glm_loop_read_plan
        from mstar.model.loader import load_weights
        from mstar.model.loader.iterators import iter_safetensors_shards

        index_file = Path(source) / "model.safetensors.index.json"
        if not index_file.is_file():
            load_weights(language_model, source, device=device, quant_methods=QUANT_METHODS)
            return
        checkpoint_keys = list(json.loads(index_file.read_text())["weight_map"])
        rank, size = (0, 1) if tp_group is None else (tp_group.rank, tp_group.world_size)
        keys, specs = build_glm_loop_read_plan(
            checkpoint_keys, self.config, rank, size, load_mtp=language_model.mtp is not None)
        logger.info("GlmLoopModel read plan: %d/%d keys, %d sliced (tp %d/%d)",
                    len(keys), len(checkpoint_keys), len(specs), rank, size)
        language_model.load_weights(iter_safetensors_shards(
            source, device=device, keys=keys, slice_spec=specs.get, quant_methods=QUANT_METHODS))

    def _create_vision_submodule(self, source: str, device: str, dtype: torch.dtype) -> NodeSubmodule:
        """The ViT and projector, bf16 in every checkpoint, on this node's one GPU."""
        from mstar.model.components.glm_vision import GlmVisionEncoderSubmodule, GlmVisionModel
        from mstar.model.glm_loop.weight_loader import VISION_PREFIX
        from mstar.model.loader.iterators import iter_safetensors_shards

        if self.vision_config is None:
            raise ValueError(f"{self.NAME} is served text only (vision: false), but the deployment places a "
                             f"{VISION.node} node; drop it from `node_groups`")
        with torch.device("meta"):
            tower = GlmVisionModel(self.vision_config, VISION_TOKENS, model_name=self.NAME)
        # the rope's frequencies are recomputed in fp32 on the device (`VisionRotaryEmbedding(keep_fp32=True)`)
        tower = tower.to(dtype).to_empty(device=device)
        loaded = tower.load_weights(
            iter_safetensors_shards(source, device=device, prefix=VISION_PREFIX, quant_methods=QUANT_METHODS),
            VISION_PREFIX)
        missing = sorted({name for name, _ in tower.named_parameters()} - loaded)
        if missing:
            raise RuntimeError(f"{source} has no weights for {len(missing)} vision parameters, e.g. {missing[:3]}")
        tower.requires_grad_(False).eval()
        logger.info("Loaded GLM-5.4's vision tower onto %s", device)
        normalizer = BytePatchNormalizer.from_processor(self.image_processor).to(device)
        return GlmVisionEncoderSubmodule(tower, self.vision_config, VISION.output, normalizer)
