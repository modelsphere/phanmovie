"""DFR (Detailing-First Refinement) high-quality workflow metadata.

Uses the distilled transformer plus the
DFR detailing IC-LoRA, with the style LoRA optionally mounted on top. Like the
other workflows, generation runs in the one-shot CLI worker
(``phanmovie_executor.worker.cli_runner`` → ``python3 -m phanmovie_executor.pipelines.dfr.run``); this
module only declares the model id and the request schema.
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


class DFRParameters(WorkflowParameters):
    """Request schema for ``dfr_high_quality``.

    ``spatial_upscalings`` maps to DFR's staged spatial refinement (1 = one 2x
    stage, 2 = two stages with a full-res epilogue); ``temporal_upscalings``
    maps to the temporal upscaler rounds (0/1/2, doubling playback fps each
    round while preserving duration).
    """

    #: 1 or 2 spatial refinement rounds (DFR's own default is 1).
    spatial_upscalings: int = Field(default=1)
    #: 0, 1 or 2 temporal upscaling rounds.
    temporal_upscalings: int = Field(default=0)

    @field_validator("spatial_upscalings")
    @classmethod
    def _spatial_choice(cls, v: int) -> int:
        if v not in (1, 2):
            raise ValueError(f"spatial_upscalings must be 1 or 2, got {v}")
        return v

    @field_validator("temporal_upscalings")
    @classmethod
    def _temporal_choice(cls, v: int) -> int:
        if v not in (0, 1, 2):
            raise ValueError(f"temporal_upscalings must be 0, 1 or 2, got {v}")
        return v

    @model_validator(mode="after")
    def _resolution_for_spatial_rounds(self) -> "DFRParameters":
        # Two spatial rounds run the first stage at 1/4 resolution, so both
        # dimensions must be divisible by 128 (one round only needs 64, which
        # the base validator already enforces).
        if self.spatial_upscalings == 2:
            divisor = 128
            if self.width % divisor or self.height % divisor:
                raise ValueError(
                    f"with spatial_upscalings=2, width/height must both be divisible "
                    f"by {divisor}, got {self.width}x{self.height}"
                )
        return self


class DFRHighQualityWorkflow(BaseWorkflow):
    name: ClassVar[str] = "dfr_high_quality"
    display_name: ClassVar[str] = "提示词生成"
    description: ClassVar[str] = (
        "Detailing-First Refinement: the distilled LTX-2.5 transformer generates at reduced "
        "resolution, then the DFR detailing IC-LoRA refines and upscales it over one or two "
        "spatial stages. Optional temporal upscaling doubles the frame rate while keeping the "
        "clip duration. The server-configured style LoRA is mounted on both stages."
    )
    supports_t2v: ClassVar[bool] = True
    supports_i2v: ClassVar[bool] = True
    supports_a2v: ClassVar[bool] = False

    parameters_class: ClassVar[type[WorkflowParameters]] = DFRParameters

    def build_pipeline(self, ctx: WorkflowRuntimeContext) -> Any:
        raise NotImplementedError(
            "DFRHighQualityWorkflow is executed via the CLI runner "
            "(phanmovie_executor.worker.cli_runner); build_pipeline is unused in this architecture."
        )

    def run(
        self,
        pipeline: Any,
        params: WorkflowParameters,
        ctx: WorkflowRuntimeContext,
        helpers: RunHelpers,
    ) -> WorkflowArtifacts:
        raise NotImplementedError(
            "DFRHighQualityWorkflow is executed via the CLI runner "
            "(phanmovie_executor.worker.cli_runner); run() is unused in this architecture."
        )


__all__ = ["DFRParameters", "DFRHighQualityWorkflow"]
