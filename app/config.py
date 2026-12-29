"""Configuration for the phanmovie backend.

Settings are read from environment variables prefixed with ``PHANMOVIE_`` (a
``./.env`` file in the cwd is honoured if present — **plain line format,
``KEY=value``, comments starting with ``#`` are ignored**).
The two-stage guider defaults also accept ``STAGE1_VIDEO_CFG``,
``STAGE1_VIDEO_STG`` and ``STAGE1_AUDIO_CFG`` without the prefix.

This module avoids ``pydantic-settings`` so it can run on hosts where the
dependency isn't pip-installed (e.g. running against a system Python with only
``torch`` + ``flask`` + ``pydantic``).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from phanmovie_router.protocol import DEFAULT_REFERENCE_WORKFLOW, REFERENCE_WORKFLOWS, WORKFLOWS
from phanmovie_router.protocol.env import load_env


EXECUTION_GROUP_SIZE = {"per_gpu": 1, "dual_gpu_shared_dev": 2}
DEFAULT_RETENTION_HOURS = 24
DEFAULT_ARCHIVE_REQUESTS = True
DEFAULT_ENHANCER_MAX_TOKENS = 16384
DEFAULT_ENHANCER_CONNECT_TIMEOUT_S = 10.0
DEFAULT_ENHANCER_WRITE_TIMEOUT_S = 60.0
DEFAULT_ENHANCER_TIMEOUT_S = 60.0
DEFAULT_ENHANCER_PRIMARY_MODEL = "Qwen3.6-35B-A3B"
DEFAULT_ENHANCER_PRIMARY_TIMEOUT_S = 60.0


def parse_lora_spec(spec: str | None, default_strength: float = 1.0) -> list[tuple[str, float]]:
    """Parse ``/a.safetensors:0.5,/b.safetensors:0.7`` into ``[(path, strength), ...]``.

    Entries are comma separated; the text after the last ``:`` is the strength
    when it parses as a number, otherwise the whole entry is the path and
    ``default_strength`` applies. Empty entries are ignored, so ``""`` means
    "no LoRA".
    """
    out: list[tuple[str, float]] = []
    for raw in (spec or "").split(","):
        entry = raw.strip()
        if not entry:
            continue
        path, strength = entry, float(default_strength)
        head, sep, tail = entry.rpartition(":")
        if sep and head.strip():
            try:
                strength = float(tail)
            except ValueError:
                pass
            else:
                path = head.strip()
        if not math.isfinite(strength):
            raise ValueError(f"LoRA strength must be finite: {entry!r}")
        out.append((path, strength))
    return out


def format_lora_spec(entries) -> str:
    """Inverse of :func:`parse_lora_spec` (always writes explicit strengths)."""
    return ",".join(f"{path}:{strength:g}" for path, strength in entries)


def _get_str(env: dict[str, str], key: str, default: str = "") -> str:
    return env.get(key, default) or default


def _get_int(env: dict[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from e


def _get_float(env: dict[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"{key} must be a number, got {raw!r}") from e


def parse_unit_strength(value: Any, name: str = "strength") -> float:
    """Finite [0, 1] strength, accepting legacy boolean settings as 0/1."""
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"true", "yes", "on"}:
            value = 1.0
        elif value in {"false", "no", "off"}:
            value = 0.0
    try:
        strength = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number in [0, 1]") from exc
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return strength


@dataclass(frozen=True)
class Settings:
    """Phanmovie runtime settings (parsed out of PHANMOVIE_* env vars)."""

    # ---------- HTTP ----------
    host: str = "0.0.0.0"
    port: int = 8000
    # Number of reverse-proxy hops to trust for X-Forwarded-* (0 = trust none,
    # e.g. when the service is exposed directly).
    proxy_hops: int = 1
    public_base_url: str = ""

    # ---------- Model assets (paths relative to ``model_root``) ----------
    model_root: str = "/mnt/models/LTX-2.5"
    transformer: str = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
    text_encoder: str = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
    video_vae: str = "vae/ltx-2.5-video-vae-bf16.safetensors"
    audio_vae: str = "vae/ltx-2.5-audio-vae-bf16.safetensors"
    duration_head: str = "model_patches/ltx-2.5-duration-head-bf16.safetensors"
    spatial_upsampler: str = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    temporal_upsampler: str = "latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors"
    distilled_lora: str = "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
    distilled_lora_strength: float = 0.8
    style_lora_path: str = ""
    style_lora_strength: float = 1.0
    style_lora_map: str = "{}"  # JSON: public use_lora key -> server checkpoint path

    # ---------- DFR (detailing-first refinement) ----------
    # DFR runs on the distilled transformer plus its detailing IC-LoRA.
    dfr_transformer: str = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
    dfr_detailing_lora: str = "loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"

    # Default for dfr_msr jobs; explicit per-request values take precedence.
    dfr_msr_stage_2: float = 0.0
    # Backend selected by the console reference-generation tab.
    reference_workflow: str = DEFAULT_REFERENCE_WORKFLOW

    # ---------- MSR (multi-subject reference) ----------
    # MSR / AVref LoRA carrying the learned reference-slot embeddings.
    msr_lora: str = (
        "/mnt/models/LTX-2.5-Multiple-Subject-Reference/"
        "LTX-2.5-Licon-MSR-V2.safetensors"
    )
    msr_lora_strength: float = 1.0
    # Reference slot length in frames (25 or 33). Both are valid for MSR checkpoints.
    msr_reference_frames: int = 33
    # Stage 2 of the MSR recipe is a distilled-LoRA low-noise refinement.
    msr_distilled_lora_strength: float = 1.0
    msr_stage2_sigmas: str = "0.909375,0.725,0.421875,0.0"
    # Stage 1 sigma schedule resolution (LTX2Scheduler steps).
    msr_num_inference_steps: int = 30

    # ---------- Worker pool ----------
    gpu_ids: str = "0"
    pool: str = ""
    execution_mode: str = "per_gpu"
    # Wall-clock budget from child startup through output validation, in seconds.
    ltx_timeout: float = 3600.0
    workflow_gpu_map: str = ""  # JSON: {"<wf_name>": [0,1,2]}

    # ---------- Outputs ----------
    output_dir: str = "outputs"
    archive_requests: bool = DEFAULT_ARCHIVE_REQUESTS
    retention_hours: int = DEFAULT_RETENTION_HOURS
    reaper_interval_s: float = 300.0

    # ---------- Prompt enhancement (phanmovie_service/preprocess.py) ----------
    service_disable_prompt_enhancement: bool = False  # Test deployments only.
    # PRIMARY_* identifies the direct endpoint in either request order.
    enhancer_external_first: bool = True
    enhancer_primary_base_url: str = ""
    enhancer_primary_model: str = DEFAULT_ENHANCER_PRIMARY_MODEL
    enhancer_primary_api_key: str = field(default="", repr=False)
    enhancer_primary_timeout_s: float = DEFAULT_ENHANCER_PRIMARY_TIMEOUT_S
    enhancer_base_url: str = ""  # CSV in priority order, shared model names and credentials.
    enhancer_model: str = ""  # CSV in priority order; first successful rewrite wins.
    enhancer_api_key: str = field(default="", repr=False)
    enhancer_connect_timeout_s: float = DEFAULT_ENHANCER_CONNECT_TIMEOUT_S
    enhancer_write_timeout_s: float = DEFAULT_ENHANCER_WRITE_TIMEOUT_S
    enhancer_timeout_s: float = DEFAULT_ENHANCER_TIMEOUT_S  # Socket read timeout.
    enhancer_temperature: float | None = None
    enhancer_max_tokens: int = DEFAULT_ENHANCER_MAX_TOKENS
    # Outbound proxy for the enhancer call: socks5h://, socks5://, http://,
    # https://. Empty = direct (or whatever HTTPS_PROXY is set to).
    enhancer_proxy: str = ""
    # Guidance/system prompt file. Empty = ``_assets_/enhancement_guidance.md``.
    enhancer_guidance: str = ""

    # ---------- Defaults for incoming requests ----------
    # Two-stage dev guider defaults; request overrides take precedence.
    stage1_video_cfg: float = 3.0
    stage1_video_stg: float = 1.0
    stage1_audio_cfg: float = 7.0

    # ---------- Tuning knobs ----------
    # trim:  每次调用结束归还显存(empty_cache),最稳
    # defer: 模型常驻显存,最快但容易叠爆
    alloc_trim: str = "trim"
    # transformer / 各类子 model 的权重 offload(none=全放 GPU,cpu=流式从 CPU 内存)
    offload_mode: str = "none"
    # Gemma text encoder 专用 offload。cpu 省 24GB VRAM,代价每次请求 +5~10s
    prompt_encoder_offload: str = "cpu"

    # ---------- Workflow defaults ----------
    def stage1_guider_defaults(self) -> dict[str, float]:
        return dict(video_cfg=self.stage1_video_cfg, video_stg=self.stage1_video_stg,
                    audio_cfg=self.stage1_audio_cfg)

    # ---------- Resolution of relative paths ----------
    def resolved(self, p: str) -> str:
        if not p:
            return ""
        if os.path.isabs(p):
            return p
        return os.path.join(self.model_root, p)

    @property
    def transformer_path(self) -> str:    return self.resolved(self.transformer)

    @property
    def text_encoder_path(self) -> str:   return self.resolved(self.text_encoder)

    @property
    def video_vae_path(self) -> str:      return self.resolved(self.video_vae)

    @property
    def audio_vae_path(self) -> str:      return self.resolved(self.audio_vae)

    @property
    def duration_head_path(self) -> str:  return self.resolved(self.duration_head)

    @property
    def spatial_upsampler_path(self) -> str: return self.resolved(self.spatial_upsampler)

    @property
    def temporal_upsampler_path(self) -> str: return self.resolved(self.temporal_upsampler)

    @property
    def distilled_lora_path(self) -> str: return self.resolved(self.distilled_lora)

    @property
    def dfr_transformer_path(self) -> str: return self.resolved(self.dfr_transformer)

    @property
    def dfr_detailing_lora_path(self) -> str: return self.resolved(self.dfr_detailing_lora)

    def style_loras(self) -> dict[str, str]:
        """Public ``use_lora`` key -> normalised LoRA list spec.

        Every value (``PHANMOVIE_STYLE_LORA_PATH`` and each map entry) may be a
        comma-separated list ``/a.safetensors:0.5,/b.safetensors:0.7``; entries without
        ``:strength`` use ``PHANMOVIE_STYLE_LORA_STRENGTH``. The returned specs
        always carry resolved paths and explicit strengths.
        """
        try:
            values = json.loads(self.style_lora_map)
        except (ValueError, TypeError) as exc:
            raise ValueError("PHANMOVIE_STYLE_LORA_MAP must be a JSON object") from exc
        if not isinstance(values, dict) or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v
            for k, v in values.items()
        ):
            raise ValueError("PHANMOVIE_STYLE_LORA_MAP must map non-empty keys to checkpoint paths")

        def normalise(spec: str) -> str:
            entries = parse_lora_spec(spec, self.style_lora_strength)
            return format_lora_spec((self.resolved(p), s) for p, s in entries)

        return {"phanmovie": normalise(self.style_lora_path), **{
            k: normalise(v) for k, v in values.items()
        }}

    # ---------- GPU selection ----------
    def gpu_indices(self) -> list[int]:
        if not self.gpu_ids.strip():
            return []
        return [int(x.strip()) for x in self.gpu_ids.split(",") if x.strip()]

    def workflow_gpu_map_parsed(self) -> dict[str, list[int]]:
        if not self.workflow_gpu_map.strip():
            return {}
        try:
            raw = json.loads(self.workflow_gpu_map)
        except json.JSONDecodeError as e:
            raise ValueError(f"PHANMOVIE_WORKFLOW_GPU_MAP is not valid JSON: {e}") from e
        if not isinstance(raw, dict):
            raise ValueError("PHANMOVIE_WORKFLOW_GPU_MAP must be a JSON object")
        out: dict[str, list[int]] = {}
        for k, v in raw.items():
            if not isinstance(v, list) or not all(isinstance(x, int) for x in v):
                raise ValueError("PHANMOVIE_WORKFLOW_GPU_MAP: each value must be a list of integers")
            out[str(k)] = list(v)
        return out

    def gpus_for_workflow(self, workflow_name: str) -> list[int]:
        mapping = self.workflow_gpu_map_parsed()
        return mapping.get(workflow_name, self.gpu_indices())


_ENV_MAP: dict[str, tuple[str, type]] = {
    "PHANMOVIE_HOST": ("host", str),
    "PHANMOVIE_PORT": ("port", int),
    "PHANMOVIE_PROXY_HOPS": ("proxy_hops", int),
    "PHANMOVIE_PUBLIC_BASE_URL": ("public_base_url", str),
    "PHANMOVIE_MODEL_ROOT": ("model_root", str),
    "PHANMOVIE_TRANSFORMER": ("transformer", str),
    "PHANMOVIE_TEXT_ENCODER": ("text_encoder", str),
    "PHANMOVIE_VIDEO_VAE": ("video_vae", str),
    "PHANMOVIE_AUDIO_VAE": ("audio_vae", str),
    "PHANMOVIE_DURATION_HEAD": ("duration_head", str),
    "PHANMOVIE_SPATIAL_UPSAMPLER": ("spatial_upsampler", str),
    "PHANMOVIE_TEMPORAL_UPSAMPLER": ("temporal_upsampler", str),
    "PHANMOVIE_DISTILLED_LORA": ("distilled_lora", str),
    "PHANMOVIE_DISTILLED_LORA_STRENGTH": ("distilled_lora_strength", float),
    "PHANMOVIE_STYLE_LORA_PATH": ("style_lora_path", str),
    "PHANMOVIE_STYLE_LORA_STRENGTH": ("style_lora_strength", float),
    "PHANMOVIE_STYLE_LORA_MAP": ("style_lora_map", str),
    "PHANMOVIE_DFR_TRANSFORMER": ("dfr_transformer", str),
    "PHANMOVIE_DFR_DETAILING_LORA": ("dfr_detailing_lora", str),
    "PHANMOVIE_DFR_MSR_STAGE_2": ("dfr_msr_stage_2", float),
    "PHANMOVIE_REFERENCE_WORKFLOW": ("reference_workflow", str),
    "PHANMOVIE_MSR_LORA": ("msr_lora", str),
    "PHANMOVIE_MSR_LORA_STRENGTH": ("msr_lora_strength", float),
    "PHANMOVIE_MSR_REFERENCE_FRAMES": ("msr_reference_frames", int),
    "PHANMOVIE_MSR_DISTILLED_LORA_STRENGTH": ("msr_distilled_lora_strength", float),
    "PHANMOVIE_MSR_STAGE2_SIGMAS": ("msr_stage2_sigmas", str),
    "PHANMOVIE_MSR_NUM_INFERENCE_STEPS": ("msr_num_inference_steps", int),
    "PHANMOVIE_POOL": ("pool", str),
    "PHANMOVIE_GPU_IDS": ("gpu_ids", str),
    "PHANMOVIE_EXECUTION_MODE": ("execution_mode", str),
    "LTX_TIMEOUT": ("ltx_timeout", float),
    "PHANMOVIE_WORKFLOW_GPU_MAP": ("workflow_gpu_map", str),
    "PHANMOVIE_OUTPUT_DIR": ("output_dir", str),
    "PHANMOVIE_ARCHIVE_REQUESTS": ("archive_requests", bool),
    "PHANMOVIE_RETENTION_HOURS": ("retention_hours", int),
    "PHANMOVIE_REAPER_INTERVAL_S": ("reaper_interval_s", float),
    "STAGE1_VIDEO_CFG": ("stage1_video_cfg", float),
    "STAGE1_VIDEO_STG": ("stage1_video_stg", float),
    "STAGE1_AUDIO_CFG": ("stage1_audio_cfg", float),
    "PHANMOVIE_ALLOC_TRIM": ("alloc_trim", str),
    "PHANMOVIE_OFFLOAD_MODE": ("offload_mode", str),
    "PHANMOVIE_PROMPT_ENCODER_OFFLOAD": ("prompt_encoder_offload", str),
    "PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT": ("service_disable_prompt_enhancement", bool),
    "PHANMOVIE_ENHANCER_EXTERNAL_FIRST": ("enhancer_external_first", bool),
    "PHANMOVIE_ENHANCER_PRIMARY_BASE_URL": ("enhancer_primary_base_url", str),
    "PHANMOVIE_ENHANCER_PRIMARY_MODEL": ("enhancer_primary_model", str),
    "PHANMOVIE_ENHANCER_PRIMARY_API_KEY": ("enhancer_primary_api_key", str),
    "PHANMOVIE_ENHANCER_PRIMARY_TIMEOUT_S": ("enhancer_primary_timeout_s", float),
    "PHANMOVIE_ENHANCER_BASE_URL": ("enhancer_base_url", str),
    "PHANMOVIE_ENHANCER_MODEL": ("enhancer_model", str),
    "PHANMOVIE_ENHANCER_API_KEY": ("enhancer_api_key", str),
    "PHANMOVIE_ENHANCER_CONNECT_TIMEOUT_S": ("enhancer_connect_timeout_s", float),
    "PHANMOVIE_ENHANCER_WRITE_TIMEOUT_S": ("enhancer_write_timeout_s", float),
    "PHANMOVIE_ENHANCER_TIMEOUT_S": ("enhancer_timeout_s", float),
    "PHANMOVIE_ENHANCER_TEMPERATURE": ("enhancer_temperature", float),
    "PHANMOVIE_ENHANCER_MAX_TOKENS": ("enhancer_max_tokens", int),
    "PHANMOVIE_ENHANCER_PROXY": ("enhancer_proxy", str),
    "PHANMOVIE_ENHANCER_GUIDANCE": ("enhancer_guidance", str),
}


_SETTINGS_SINGLETON: Settings | None = None


def get_settings(*, reload: bool = False) -> Settings:
    """Load settings once and cache the result."""
    global _SETTINGS_SINGLETON
    if _SETTINGS_SINGLETON is not None and not reload:
        return _SETTINGS_SINGLETON

    env = load_env()

    kwargs: dict[str, Any] = {}
    for env_key, (field_name, typ) in _ENV_MAP.items():
        if env_key not in env:
            continue
        raw = env[env_key]
        if field_name == "enhancer_temperature" and not raw.strip():
            continue
        if field_name == "dfr_msr_stage_2":
            kwargs[field_name] = parse_unit_strength(raw, env_key)
        elif field_name == "public_base_url":
            base = raw.strip()
            if base:
                url = urlsplit(base)
                if (url.scheme not in ("http", "https") or not url.hostname
                        or url.username is not None or url.query or url.fragment):
                    raise ValueError(f"{env_key} must be an HTTP(S) origin with an optional path prefix")
            kwargs[field_name] = base.rstrip("/")
        elif typ is bool:
            value = raw.strip().lower()
            if value not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                raise ValueError(f"{env_key} must be true/false, 1/0, yes/no or on/off")
            kwargs[field_name] = value in {"true", "1", "yes", "on"}
        elif typ is int:
            kwargs[field_name] = _get_int(env, env_key, 0)
        elif typ is float:
            kwargs[field_name] = _get_float(env, env_key, 0.0)
        else:
            kwargs[field_name] = raw

    s = Settings(**kwargs)
    if s.pool and s.pool not in WORKFLOWS:
        raise ValueError("unsupported PHANMOVIE_POOL")
    if s.execution_mode not in EXECUTION_GROUP_SIZE:
        raise ValueError(f"unsupported PHANMOVIE_EXECUTION_MODE: {s.execution_mode}")
    if s.pool and s.execution_mode == "per_gpu":
        raise ValueError("a named pool requires dual_gpu_shared_dev")
    # Post-validate
    if not s.gpu_ids.strip():
        raise ValueError("PHANMOVIE_GPU_IDS must be a non-empty comma list")
    if not math.isfinite(s.ltx_timeout) or s.ltx_timeout <= 0:
        raise ValueError("LTX_TIMEOUT must be positive and finite (seconds)")
    for key, value in (
        ("PHANMOVIE_ENHANCER_CONNECT_TIMEOUT_S", s.enhancer_connect_timeout_s),
        ("PHANMOVIE_ENHANCER_WRITE_TIMEOUT_S", s.enhancer_write_timeout_s),
        ("PHANMOVIE_ENHANCER_TIMEOUT_S", s.enhancer_timeout_s),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite (seconds)")
    if s.reference_workflow not in REFERENCE_WORKFLOWS:
        raise ValueError("PHANMOVIE_REFERENCE_WORKFLOW must be dfr_msr or msr_two_stages")
    for key, value in s.stage1_guider_defaults().items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"STAGE1_{key.upper()} must be finite and >= 0")
    if s.retention_hours < 1 or not math.isfinite(s.reaper_interval_s) or s.reaper_interval_s <= 0:
        raise ValueError("retention hours must be >= 1 and reaper interval must be positive and finite")
    s.style_loras()  # validate the optional v3 style mapping at startup
    # Smoke-check style lora exists, warn otherwise (don't fail startup)
    _SETTINGS_SINGLETON = s
    return s


def reset_settings_cache() -> None:
    global _SETTINGS_SINGLETON
    _SETTINGS_SINGLETON = None
