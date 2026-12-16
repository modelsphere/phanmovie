"""Distilled DFR generation with MSR/AVref conditioning."""
from typing import ClassVar, Literal

from pydantic import field_validator, model_validator

from app.config import parse_unit_strength

from .msr_two_stages import MSRParameters, MSRTwoStagesWorkflow


class DFRMSRParameters(MSRParameters):
    # Start with the complete two-stage DFR path; tiled temporal/epilogue
    # conditioning needs a separate reference-coordinate validation pass.
    spatial_upscalings: Literal[1] = 1
    temporal_upscalings: Literal[0] = 0
    # None preserves the distinction between omitted and explicit zero after model_dump.
    msr_stage_2: float | None = None

    @field_validator("msr_stage_2", mode="before")
    @classmethod
    def _stage_2_strength(cls, value):
        return None if value is None else parse_unit_strength(value, "msr_stage_2")

    @model_validator(mode="after")
    def _distilled_options(self):
        if self.num_inference_steps is not None or any(
            getattr(self, key) is not None
            for key in ("video_cfg", "audio_cfg", "video_stg", "audio_stg",
                        "video_rescale", "audio_rescale")
        ):
            raise ValueError("dfr_msr uses the fixed distilled schedule without CFG/STG overrides")
        if self.audio_ref1 and not self.reference_images:
            raise ValueError("audio_ref1 requires pic1, not just a background")
        return self


class DFRMSRWorkflow(MSRTwoStagesWorkflow):
    name: ClassVar[str] = "dfr_msr"
    display_name: ClassVar[str] = "LTX-2.5 DFR + MSR"
    description: ClassVar[str] = (
        "Distilled DFR with MSR image/AVref audio references in stage 1, generated "
        "keyframes and spatial detailing. Optional MSR conditioning in stage 2."
    )
    parameters_class = DFRMSRParameters
