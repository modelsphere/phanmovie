"""Inference settings used by both the scheduler and GPU processes."""

from typing import Any


def settings_snapshot(settings) -> dict[str, Any]:
    """Build a small picklable dict describing model paths & constants."""
    return {
        "transformer_path": settings.transformer_path,
        "text_encoder_path": settings.text_encoder_path,
        "video_vae_path": settings.video_vae_path,
        "audio_vae_path": settings.audio_vae_path,
        "duration_head_path": settings.duration_head_path or None,
        "spatial_upsampler_path": settings.spatial_upsampler_path or None,
        "temporal_upsampler_path": settings.temporal_upsampler_path or None,
        # ``path:strength[,path:strength...]``; strengths resolved, paths absolute.
        "style_lora_path": settings.style_loras()["phanmovie"],
        "style_lora_strength": settings.style_lora_strength,
        "style_lora_map": settings.style_loras(),
        "distilled_lora_path": settings.distilled_lora_path or "",
        "distilled_lora_strength": settings.distilled_lora_strength,
        # ---- DFR workflow ----
        "dfr_transformer_path": settings.dfr_transformer_path,
        "dfr_msr_stage_2": settings.dfr_msr_stage_2,
        "dfr_detailing_lora_path": settings.dfr_detailing_lora_path,
        "output_root": settings.output_dir,
        "alloc_trim": settings.alloc_trim,                  # not read by CLI; logged
        "offload_mode": settings.offload_mode,              # not read by CLI; logged
        "prompt_encoder_offload": settings.prompt_encoder_offload,  # not read by CLI; logged
        # ---- MSR workflow ----
        "msr_lora_path": settings.msr_lora or "",
        "msr_lora_strength": settings.msr_lora_strength,
        "reference_frames": settings.msr_reference_frames,
        "num_inference_steps": settings.msr_num_inference_steps,
        "msr_distilled_lora_strength": settings.msr_distilled_lora_strength,
        "stage_2_sigmas": _parse_sigmas(settings.msr_stage2_sigmas),
        "model_paths": {
            "transformer_path": settings.transformer_path,
            "text_encoder_path": settings.text_encoder_path,
            "video_vae_path": settings.video_vae_path,
            "audio_vae_path": settings.audio_vae_path,
            "duration_head_path": settings.duration_head_path or None,
            "spatial_upsampler_path": settings.spatial_upsampler_path or None,
            "distilled_lora_path": settings.distilled_lora_path or "",
        },
    }


def _parse_sigmas(raw: str) -> list[float]:
    """Parse a comma-separated sigma schedule; last value must be 0."""
    values = [float(part) for part in str(raw).split(",") if part.strip()]
    if len(values) < 2 or values[-1] != 0.0:
        raise ValueError(f"sigma schedule must end in 0 and have >= 2 entries, got {raw!r}")
    return values
