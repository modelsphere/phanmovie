"""MSR multi-subject reference workflow metadata.

Like ``ti2vid_two_stages``, generation is executed by the one-shot CLI worker
(``phanmovie_executor.worker.cli_runner``), which for this workflow launches
``python3 -m phanmovie_executor.pipelines.msr.run`` in the GPU child process. This module only
declares the public model id and the request schema.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from pydantic import Field, field_validator, model_validator

from .base import (
    BaseWorkflow,
    RunHelpers,
    WorkflowArtifacts,
    WorkflowParameters,
    WorkflowRuntimeContext,
)

logger = logging.getLogger(__name__)

#: Slot ids ``audio_refN`` may use — each one pairs with ``picN``.
MAX_AUDIO_SLOTS = 2
MAX_SUBJECT_IMAGES = 4


class MSRParameters(WorkflowParameters):
    """Request schema for ``msr_two_stages``.

    References are positional: ``reference_images[0]`` is ``pic1`` (and owns
    ``audio_ref1``), ``reference_images[1]`` is ``pic2``, and so on. The
    optional background always takes the last slot id, matching the training
    layout of the MSR checkpoints.
    """

    reference_images: list[str] = Field(default_factory=list, max_length=MAX_SUBJECT_IMAGES + 1)
    background_image: str | None = None
    # Internal V3 staging flag; never exposed as a native client control.
    auto_classify_background: bool = False

    #: Base-schema ``image`` is reinterpreted as the first subject reference (see
    #: ``_resolve_references``) so a client that only knows the OpenAI field works.
    audio_ref1: str | None = None
    audio_ref2: str | None = None

    #: Reference slot length. Both 25 and 33 are valid MSR checkpoints; 33 is the
    #: value the sample workflow and the V2 LoRA metadata use.
    reference_frames: int | None = None
    reference_strength: float = 1.0
    audio_reference_strength: float = 1.0

    @field_validator("reference_frames")
    @classmethod
    def _frames_choice(cls, v: int | None) -> int | None:
        if v is not None and v not in (25, 33):
            raise ValueError(f"reference_frames must be 25 or 33, got {v}")
        return v

    @field_validator("reference_strength")
    @classmethod
    def _fixed_reference_strength(cls, v: float) -> float:
        # Partial image guidance allocates a quadratic attention mask.
        return 1.0

    @field_validator("audio_reference_strength")
    @classmethod
    def _strength_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"must be in [0, 1], got {v}")
        return v

    @model_validator(mode="after")
    def _resolve_references(self) -> "MSRParameters":
        refs = [str(r) for r in self.reference_images if r]
        if not refs and self.image:
            refs = [self.image]
        if not refs and not self.background_image:
            raise ValueError("at least one of reference_images / background_image / image is required")
        limit = MAX_SUBJECT_IMAGES + int(self.auto_classify_background and not self.background_image)
        if len(refs) > limit:
            raise ValueError(
                f"at most {MAX_SUBJECT_IMAGES} subject references are supported, got {len(refs)}"
            )
        if self.audio_ref2 and not self.audio_ref1:
            raise ValueError("audio_ref2 requires audio_ref1 (audio slots must be contiguous from pic1)")
        if self.audio_ref2 and len(refs) < 2:
            raise ValueError("audio_ref2 requires a second reference image (pic2)")
        object.__setattr__(self, "reference_images", refs)
        return self

    def audio_slots(self) -> dict[int, str]:
        """Slot id -> audio source, for the slots the request actually filled."""
        slots: dict[int, str] = {}
        if self.audio_ref1:
            slots[1] = self.audio_ref1
        if self.audio_ref2:
            slots[2] = self.audio_ref2
        return slots

    def references(self) -> list[tuple[str, bool]]:
        """``(source, is_background)`` in the order the guide slots them."""
        refs = [(p, False) for p in self.reference_images]
        if self.background_image:
            refs.append((self.background_image, True))
        return refs


class MSRTwoStagesWorkflow(BaseWorkflow):
    name: ClassVar[str] = "msr_two_stages"
    display_name: ClassVar[str] = "LTX-2.5 MSR Multi-Reference Two-Stage"
    description: ClassVar[str] = (
        "Multi-subject reference generation: up to four subject images plus a background, "
        "each encoded as its own reference slot with the MSR LoRA's learned slot embedding, "
        "and up to two audio references paired with pic1/pic2 (AVref). Stage 1 samples at half "
        "resolution with CFG, stage 2 upscales 2x and refines with the distilled LoRA."
    )
    supports_t2v: ClassVar[bool] = False
    supports_i2v: ClassVar[bool] = True
    supports_a2v: ClassVar[bool] = True

    parameters_class: ClassVar[type[WorkflowParameters]] = MSRParameters

    def build_pipeline(self, ctx: WorkflowRuntimeContext) -> Any:
        raise NotImplementedError(
            "MSRTwoStagesWorkflow is executed via the CLI runner "
            "(phanmovie_executor.pipelines.msr.run); build_pipeline is unused in this architecture."
        )

    def run(
        self,
        pipeline: Any,
        params: WorkflowParameters,
        ctx: WorkflowRuntimeContext,
        helpers: RunHelpers,
    ) -> WorkflowArtifacts:
        raise NotImplementedError(
            "MSRTwoStagesWorkflow is executed via the CLI runner "
            "(phanmovie_executor.pipelines.msr.run); run() is unused in this architecture."
        )


__all__ = ["MSRParameters", "MSRTwoStagesWorkflow"]
