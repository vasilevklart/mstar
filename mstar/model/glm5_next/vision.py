"""GLM-5.3-Flash's vision_encoder node, the GLM-5 family's (``components.glm_vision``), and the text its processor
writes around a video's frame groups."""
from __future__ import annotations

from mstar.model.components.glm_vision import (
    GlmVisionEncoderSubmodule,
    frame_group_timestamps,
    video_frames_text,
)

__all__ = ["Glm5NextVisionEncoderSubmodule", "frame_group_timestamps", "video_frames_text"]


class Glm5NextVisionEncoderSubmodule(GlmVisionEncoderSubmodule):
    """The vision_encoder node over GLM-5.3-Flash's tower."""
