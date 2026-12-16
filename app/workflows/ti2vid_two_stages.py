"""Workflow metadata shared by the API and the native two-stage executor."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from .base import (
    BaseWorkflow,
    RunHelpers,
    WorkflowArtifacts,
    WorkflowParameters,
    WorkflowRuntimeContext,
)

logger = logging.getLogger(__name__)


class TI2VidTwoStagesWorkflow(BaseWorkflow):
    name: ClassVar[str] = "ti2vid_two_stages"
    display_name: ClassVar[str] = "LTX-2.5 Two-Stage (dev + style + distilled)"
    description: ClassVar[str] = (
        "Stage 1: low-res CFG-guided generation with the dev transformer and the "
        "server-configured style LoRA. Stage 2: 2x latent upscaling + distilled-LoRA "
        "refinement for high quality at the target resolution."
    )
    supports_t2v: ClassVar[bool] = True
    supports_i2v: ClassVar[bool] = True
    supports_a2v: ClassVar[bool] = False

    def build_pipeline(self, ctx: WorkflowRuntimeContext) -> Any:
        raise NotImplementedError(
            "TI2VidTwoStagesWorkflow is executed via the CLI runner "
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
            "TI2VidTwoStagesWorkflow is executed via the CLI runner "
            "(phanmovie_executor.worker.cli_runner); run() is unused in this architecture."
        )


__all__ = ["TI2VidTwoStagesWorkflow"]
