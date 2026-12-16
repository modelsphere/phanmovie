"""Workflow plugin base classes.

Every generation "mode" exposed by the backend (T2V two-stage, DFR, IC-LoRA, ...)
implements :class:`BaseWorkflow`. New workflows register themselves by being a
``BaseWorkflow`` subclass in a module under ``app.workflows``; no other code
needs to change to expose them.

A workflow instance is **process-local** and lives inside a worker process.
``build_pipeline`` is called at most once per (workflow, worker) the first
time a job for that workflow lands on that worker; after that the pipeline
object is reused (LoRA fusion is cheap, and the transformer-builder pattern
inside the LTX pipelines already rebuilds per call).

``run`` is invoked once per incoming HTTP job and must produce an
:class:`WorkflowArtifacts`. Raising marks the job failed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator, model_validator

# The API resolves workflow defaults before handing a request to a GPU worker.
DEFAULT_NEGATIVE_PROMPT = (
    "subtitles, blurbox, "
    "blurry, excessive noise, "
    "poor lighting, motion blur, distorted, "
    "deformed facial features, missing facial features, extra limbs, disfigured hands, "
    "wrong hand count, inconsistent perspective, camera shake, "
    "distorted voice, "
    "incorrect dialogue, extra dialogue, repetitive speech, jittery movement, "
    "inconsistent tone"
)


# ---------------------------------------------------------------------------
# Per-request input
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AutoDuration:
    min_seconds: float = 1.0
    max_seconds: float = 20.0


def resolve_frame_budget(
    num_frames: int | None,
    seconds: float | None,
    fps: float,
) -> Any:
    """Shared frame-budget rule for every workflow.

    - explicit ``num_frames`` wins
    - otherwise ``seconds * fps`` snapped up to the 8k+1 grid
    - otherwise ``AutoDuration()`` so the pipeline asks the DurationHead

    Kept as a free function (not just a method) so worker-side request builders
    can apply the exact same rule without importing the Flask-facing schema.
    """
    if num_frames is not None:
        return num_frames
    if seconds is not None and seconds > 0:
        exact = max(9, round(seconds * fps))
        snapped = ((exact - 1) // 8) * 8 + 1
        if snapped < exact:
            snapped += 8
        return snapped
    return AutoDuration()


class WorkflowParameters(BaseModel):
    """Validated generation parameters for one workflow.

    Concrete workflows subclass this to add workflow-specific knobs (e.g.
    number of keyframes, retake interval). The base class covers the
    generation API.
    """

    model_config = {"extra": "forbid"}

    prompt: str = Field(min_length=1, max_length=400000)
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT

    # Final output resolution. The two-stage pipeline upscales by 2x internally.
    height: int = 1024
    width: int = 1536

    # Duration: pass `seconds` OR `num_frames`. seconds is converted
    # internally to a frame count on the VAE's 8k+1 grid.
    seconds: float | None = None
    num_frames: int | None = None
    fps: float = 24.0

    seed: int | None = None  # None = random

    # First-frame / style reference image (optional)
    image: str | None = None  # http(s) URL or absolute local path
    image_strength: float = 1.0
    # Optional last-frame anchor (first/last-frame interpolation); requires ``image``.
    last_image: str | None = None
    # Local latent replacement avoids adding a globally-attended ending-image guide.
    # The decoded ending is not guaranteed to match the image pixel for pixel.
    # Strength controls the conditioned latent's denoise mask, not attention weight or arrival time.
    last_image_strength: float = 0.7
    # None: legacy server default; empty string: disable; otherwise a configured key.
    style_lora_key: str | None = None

    # Enhancement / guidance overrides
    #: Rewrite the prompt with the configured LLM before encoding it
    #: (see ``phanmovie_service/preprocess.py``). Distinct from ``enhance_prompt``, which is
    #: the pipeline's own in-model Gemma enhancer.
    preprocess_prompt: bool = True
    #: Legacy in-model enhancer (Gemma). Ignored by workflows that don't use it.
    enhance_prompt: bool = False
    num_inference_steps: int | None = None

    video_cfg: float | None = None
    video_stg: float | None = None
    video_rescale: float | None = None
    audio_cfg: float | None = None
    audio_stg: float | None = None
    audio_rescale: float | None = None

    @field_validator("height", "width")
    @classmethod
    def _multiple_of_64(cls, v: int) -> int:
        if v % 64 != 0:
            raise ValueError(f"must be a multiple of 64, got {v}")
        if not (256 <= v <= 1920):
            raise ValueError(f"must be in [256, 1920], got {v}")
        return v

    @field_validator("num_frames")
    @classmethod
    def _num_frames_grid(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 9 or (v - 1) % 8 != 0:
            raise ValueError(f"num_frames must be 8k+1 (9, 17, ..., 121, ...), got {v}")
        return v

    @field_validator("seconds")
    @classmethod
    def _seconds_positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("seconds must be > 0")
        return v

    @field_validator("fps")
    @classmethod
    def _fps_range(cls, v: float) -> float:
        if not (1.0 <= v <= 60.0):
            raise ValueError(f"fps must be in [1, 60], got {v}")
        return v

    @field_validator("image_strength", "last_image_strength")
    @classmethod
    def _strength_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"image strength must be in [0, 1], got {v}")
        return v

    @model_validator(mode="after")
    def _last_image_needs_first(self) -> "WorkflowParameters":
        if self.last_image and not self.image:
            raise ValueError("last_image requires image (the first frame)")
        return self

    def resolve_num_frames(self) -> Any:
        """Return either an int frame count or ``AutoDuration`` (see :func:`resolve_frame_budget`)."""
        return resolve_frame_budget(self.num_frames, self.seconds, self.fps)


# ---------------------------------------------------------------------------
# Per-request output
# ---------------------------------------------------------------------------


class WorkflowArtifacts(BaseModel):
    """What a workflow hands back after a successful run."""

    model_config = {"extra": "forbid"}

    video_path: str
    audio_path: str | None = None
    thumbnail_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Runtime context handed to each workflow
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkflowRuntimeContext:
    """All the heavy / shared state a workflow needs at build / run time.

    GPU-specific objects are typed loosely so the API can import workflow schemas.
    """

    device: Any
    transformer_path: str
    text_encoder_path: str
    video_vae_path: str
    audio_vae_path: str
    duration_head_path: str | None
    spatial_upsampler_path: str | None
    temporal_upsampler_path: str | None
    style_lora: Any
    distilled_lora: Any
    allocator_trim: Any
    offload_mode: Any
    prompt_encoder_offload: Any = None   # OffloadMode, settable independently — default None = same as offload_mode
    default_pipeline_params: Any = None  # PipelineParams from detect_params
    output_root: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers handed to run() to keep workflows boilerplate-free
# ---------------------------------------------------------------------------


@dataclass
class RunHelpers:
    """Per-job conveniences provided by the worker."""

    job_id: str
    output_dir: str  # directory where the final mp4 must land
    work_dir: str    # per-job scratch

    def output_path_for(self, filename: str) -> str:
        import os
        os.makedirs(self.output_dir, exist_ok=True)
        return os.path.join(self.output_dir, filename)

    def work_path_for(self, filename: str) -> str:
        import os
        os.makedirs(self.work_dir, exist_ok=True)
        return os.path.join(self.work_dir, filename)

    def fetch_image(self, uri: str) -> str:
        """Download (or validate) an image, return a local path under work_dir."""
        import os
        import shutil
        import uuid

        import httpx

        if uri.startswith("http://") or uri.startswith("https://"):
            local = self.work_path_for(f"image_{uuid.uuid4().hex[:8]}.png")
            with httpx.Client(follow_redirects=True, timeout=30.0) as cli:
                resp = cli.get(uri)
                resp.raise_for_status()
                with open(local, "wb") as fh:
                    fh.write(resp.content)
            return local
        if not os.path.isabs(uri):
            raise ValueError(f"image must be an absolute path or http(s) URL, got: {uri!r}")
        if not os.path.isfile(uri):
            raise ValueError(f"image path does not exist: {uri}")
        local = self.work_path_for(f"image_{uuid.uuid4().hex[:8]}" + os.path.splitext(uri)[1])
        shutil.copyfile(uri, local)
        return local


# ---------------------------------------------------------------------------
# Base workflow
# ---------------------------------------------------------------------------


class BaseWorkflow(ABC):
    """One video-generation mode (T2V 2-stage, DFR, IC-LoRA, ...).

    Lifecycle (per-worker process):
      1. ``__init__`` — cheap; should not load weights.
      2. ``build_pipeline(ctx)`` — called the first time a job for this
         workflow lands on this worker. May be slow (loads models).
      3. ``run(pipeline, params, ctx, helpers)`` — once per job.
    """

    #: Stable id exposed as ``model`` on the API. Must be unique.
    name: ClassVar[str]
    display_name: ClassVar[str] = ""
    description: ClassVar[str] = ""

    supports_t2v: ClassVar[bool] = True
    supports_i2v: ClassVar[bool] = True
    supports_a2v: ClassVar[bool] = False

    parameters_class: ClassVar[type[WorkflowParameters]] = WorkflowParameters

    @abstractmethod
    def build_pipeline(self, ctx: WorkflowRuntimeContext) -> Any:
        """Optional in-process constructor. Only used by workflows that keep
        a long-lived pipeline across jobs; CLI-runner-based workflows may
        raise ``NotImplementedError``.
        """
        raise NotImplementedError

    @abstractmethod
    def run(
        self,
        pipeline: Any,
        params: WorkflowParameters,
        ctx: WorkflowRuntimeContext,
        helpers: RunHelpers,
    ) -> WorkflowArtifacts:
        """Drive ``pipeline`` for one job. Raise on failure.

        CLI-runner-based workflows raise ``NotImplementedError`` — execution
        goes through ``phanmovie_executor.worker.cli_runner`` instead.
        """
        raise NotImplementedError
