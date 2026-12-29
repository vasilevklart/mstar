"""The image and video intake GLM-5.3-Flash and GLM-5.4 share: both checkpoints ship ``Glm5NextProcessor``, one
``<|image|>`` pad for images and video frames alike, and a vision_encoder node (``components.glm_vision``)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from jinja2 import TemplateError

from mstar.engine.state import Span
from mstar.model.base import TensorAndMetadata
from mstar.model.components.glm_vision import frame_group_timestamps, video_frames_text
from mstar.model.media_limits import read_image
from mstar.model.multimodal import (
    VIDEO,
    PromptPart,
    as_uint8_chw,
    media_walk_name,
    messages_from_parts,
    vision_encoder,
)
from mstar.model.multimodal_decoder import MediaIntake, PreparedMedia
from mstar.utils.fast_tokenize import encode_ids

# What the image and video processors read, besides the tokenizer's files
PROCESSOR_FILES = ["config.json", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"]
# the vision tower's node, and the walk a prompt with images or videos prefills on
VISION = vision_encoder()
VISION_WALK = media_walk_name([VISION])


def media_spans(
    layout: dict, length: int, advance: Callable[[int, Sequence[int]], int] | None = None,
) -> tuple[Span, ...]:
    """What the vision walk writes for a prompt of ``length`` tokens whose media runs ``layout`` places, as the one row
    of one step: an ``ids`` span for the text around each run of pads and a ``rows`` span for the run. ``advance(tokens,
    grid)`` gives how far a run moves the position counter, its tokens where None."""
    spans, end = [], 0
    for offset, tokens, grid in zip(layout["offset"], layout["tokens"], layout["grid"], strict=True):
        if offset > end:
            spans.append(Span("ids", VISION_WALK, offset - end, offset - end, "text_inputs"))
        moved = tokens if advance is None else advance(tokens, grid)
        spans.append(Span("rows", VISION_WALK, tokens, moved, "text_inputs"))
        end = offset + tokens
    if length > end:
        spans.append(Span("ids", VISION_WALK, length - end, length - end, "text_inputs"))
    return (*spans[:1], *(span._replace(opens_step=False) for span in spans[1:]))


class GlmMediaIntake:
    """A model mixin over ``NAME``, ``tokenizer``, ``model_path_hf``, ``cache_dir`` and ``vision_config``, which is None
    on a deployment that serves text only."""

    NAME: str
    vision_config: Any = None
    # the image and video intakes that feed the tower; () serves text only
    media: tuple[MediaIntake, ...] = ()

    def _init_media_intake(self, kwargs: dict) -> None:
        """Read the deployment's media budgets, and take images and videos where there is a ``vision_config``."""
        if self.vision_config is not None:
            # images and videos share the pad: a video fills one run per frame group
            pad = self.vision_config.image_token_id
            self.media = (
                MediaIntake("image", VISION, pad, self._image_intake),
                MediaIntake(VIDEO, VISION, pad, self._video_intake, runs=self._video_runs),
            )
        # The most tokens one image, and one whole video, is resized to: the processors' own budgets (8000 and
        # 240000) unless the deployment sets less, as one whose context window is shorter than those does.
        self._media_budgets: dict[str, int] = {}
        for modality, key in (("image", "max_image_tokens"), (VIDEO, "max_video_tokens")):
            budget = kwargs.get(key)
            if budget is None:
                continue
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 16:
                raise ValueError(f"{key} must be an integer of at least 16 (the processors' floor), got {budget!r}")
            self._media_budgets[modality] = budget
        self._image_processor = None
        self._video_processor = None

    def warmup_preprocess(self) -> None:
        """Build the fastokens backend and run its slower first encode, where the model takes the image and video
        prompts that use it (`_media_prompt_ids`)."""
        if self.vision_config is not None:
            encode_ids(self.tokenizer, "warm up")

    def _media_prompt_ids(
        self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], kwargs: dict,
    ) -> torch.Tensor:
        """The chat through the checkpoint's template, each attachment as its content item (an image's
        ``<|begin_of_image|><|image|><|end_of_image|>``), and each video's ``<|video|>`` written out as its frame
        groups, as ``Glm5NextProcessor`` writes them: an ``<|image|>`` per group, which intake expands."""
        metadata = (kwargs.get("input_metadata") or {}).get("video_inputs") or []
        videos = raw.get(VIDEO, [])
        if len(metadata) != len(videos):
            raise ValueError(
                f"{self.NAME} got {len(videos)} videos but sampling metadata for {len(metadata)}; videos must come "
                "through `load_video`"
            )
        try:
            text = self.tokenizer.apply_chat_template(
                messages_from_parts(parts), tokenize=False, add_generation_prompt=True,
            )
        except TemplateError as exc:
            # a chat the template refuses is the client's to fix: a 400, not a 500
            raise ValueError(f"{self.NAME}'s chat template refused the chat: {exc}") from exc
        if videos:
            pieces = text.split("<|video|>")
            if len(pieces) != len(videos) + 1:
                raise ValueError(
                    f"the rendered prompt has {len(pieces) - 1} video placeholders for {len(videos)} videos")
            text = pieces[0]
            for video, meta, after in zip(videos, metadata, pieces[1:], strict=True):
                times = frame_group_timestamps(meta["frames_indices"], meta.get("fps"), self._video_runs(video, meta))
                text += video_frames_text(times, "<|image|>") + after
        return torch.tensor(encode_ids(self.tokenizer, text), dtype=torch.long)

    # -------------------------------------------------------------------
    # Media intake
    # -------------------------------------------------------------------

    def _snapshot_dir(self) -> str:
        from mstar.utils.hf_snapshot import resolve_snapshot_dir

        return str(resolve_snapshot_dir(self.model_path_hf, self.cache_dir, allow_patterns=PROCESSOR_FILES))

    @property
    def image_processor(self):
        """The checkpoint's ``Glm5NextImageProcessor``, loaded on the first image."""
        if self._image_processor is None:
            from transformers import AutoImageProcessor

            self._image_processor = AutoImageProcessor.from_pretrained(self._snapshot_dir())
        return self._image_processor

    @property
    def video_processor(self):
        """The checkpoint's ``Glm5NextVideoProcessor``, loaded on the first video. The tower normalizes video
        patches with the image processor's settings, so the two must agree."""
        if self._video_processor is None:
            from transformers import AutoVideoProcessor

            video = AutoVideoProcessor.from_pretrained(self._snapshot_dir())
            image = self.image_processor
            for name in ("rescale_factor", "image_mean", "image_std", "temporal_patch_size", "patch_size"):
                if getattr(video, name) != getattr(image, name):
                    raise ValueError(f"{self.NAME}'s image and video processors disagree on {name}")
            self._video_processor = video
        return self._video_processor

    def max_input_files(self) -> dict[str, int]:
        # an attachment no intake takes, refused before any file is decoded
        taken = {m.modality for m in self.media}
        return {m: 0 for m in ("image", "audio", VIDEO) if m not in taken}

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        """The decoded RGB image, left uint8 ``(C, H, W)`` for the processor (the base class's floats would only
        be turned back into bytes)."""
        return TensorAndMetadata(read_image(filepath, rgb=True).to(device))

    def load_video(self, filepath: str, device: str) -> TensorAndMetadata:
        """Only the frames the checkpoint's video processor samples (2 per second), on the host."""
        from mstar.model.qwen3_5.video import sample_video

        video = sample_video(filepath, self.video_processor, name=self.NAME)
        return TensorAndMetadata(data=video.frames, metadata=video.metadata)

    def _image_intake(self, image: torch.Tensor, metadata: dict) -> PreparedMedia:
        """Resized, padded and patchified by the checkpoint's processor, left as bytes: the vision node rescales
        and normalizes them on the device."""
        out = self.image_processor(
            images=[as_uint8_chw(image, truncate=True).permute(1, 2, 0).numpy()], return_tensors="pt",
            do_rescale=False, do_normalize=False,
            # inferred, a 1, 3 or 4 px tall image would be read as channels first
            input_data_format="channels_last",
            **self._budget("image"),
        )
        grid = out["image_grid_thw"][0]
        merge = self.vision_config.spatial_merge_size
        return PreparedMedia({"pixel_values": out["pixel_values"]}, [int(grid.prod()) // merge ** 2], [grid])

    def _budget(self, modality: str) -> dict[str, int]:
        """The processor kwarg that caps an attachment's tokens, when the deployment sets one; the video processor
        names its whole-video budget as the image processor does."""
        budget = self._media_budgets.get(modality)
        return {} if budget is None else {"max_image_tokens": budget}

    def _video_runs(self, video: torch.Tensor, metadata: dict) -> int:
        """A video's runs of pads: one per frame group of ``temporal_patch_size`` sampled frames."""
        frames = len(metadata["frames_indices"])
        if frames == 0:
            # `load_video` refuses such a video first (`sample_video`)
            raise ValueError(
                f"{self.NAME} got a video with no sampled frame; one under {1 / self.video_processor.fps:g} s has none")
        t = self.vision_config.temporal_patch_size
        return (frames + t - 1) // t

    def _video_intake(self, frames: torch.Tensor, metadata: dict) -> PreparedMedia:
        """Each frame group is placed like a one-frame image."""
        from transformers.video_utils import VideoMetadata

        out = self.video_processor(
            videos=[frames.cpu()], video_metadata=[VideoMetadata(**metadata)],
            # sampled already, by `load_video`
            do_sample_frames=False,
            # bytes, normalized on the device as images are
            do_rescale=False, do_normalize=False, return_tensors="pt",
            **self._budget(VIDEO),
        )
        t, h, w = (int(n) for n in out["video_grid_thw"][0])
        if t != self._video_runs(frames, metadata):
            raise ValueError(f"the video grid has {t} frame groups for {len(metadata['frames_indices'])} frames")
        merge = self.vision_config.spatial_merge_size
        group = torch.tensor([1, h, w])
        return PreparedMedia({"pixel_values": out["pixel_values_videos"]}, [h * w // merge ** 2] * t, [group] * t)
