"""GLM-5.3-Flash's vision tower: the GLM-5 family's (``components.glm_vision``), its SwiGLUs clamped at the
checkpoint's ``swiglu_limit``, over the patches the model declares as ``VISION_TOKENS``."""
from __future__ import annotations

from mstar.model.components.glm_vision import GlmVisionModel
from mstar.model.glm5_next.config import VISION_TOKENS, Glm5NextVisionConfig


class Glm5NextVisionModel(GlmVisionModel):
    def __init__(self, config: Glm5NextVisionConfig):
        super().__init__(config, VISION_TOKENS, "GLM-5.3-Flash")
