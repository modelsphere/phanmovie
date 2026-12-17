"""Check the configured split checkpoints without importing PyTorch or reading tensors."""

import argparse
from pathlib import Path

from app.config import get_settings, parse_lora_spec
from phanmovie_router.protocol import REFERENCE_WORKFLOWS, WORKFLOWS


def checkpoints(settings, workflow, *, temporal=False):
    yield "TEXT_ENCODER", settings.text_encoder_path
    yield "VIDEO_VAE", settings.video_vae_path
    yield "AUDIO_VAE", settings.audio_vae_path
    yield "SPATIAL_UPSAMPLER", settings.spatial_upsampler_path
    if settings.duration_head_path:
        yield "DURATION_HEAD", settings.duration_head_path
    if workflow in ("dfr_high_quality", "dfr_msr"):
        yield "DFR_TRANSFORMER", settings.dfr_transformer_path
        yield "DFR_DETAILING_LORA", settings.dfr_detailing_lora_path
        if temporal and workflow == "dfr_high_quality":
            yield "TEMPORAL_UPSAMPLER", settings.temporal_upsampler_path
    else:
        yield "TRANSFORMER", settings.transformer_path
        yield "DISTILLED_LORA", settings.distilled_lora_path
    if workflow in REFERENCE_WORKFLOWS:
        yield "MSR_LORA", settings.msr_lora
    for name, spec in settings.style_loras().items():
        for filename, _ in parse_lora_spec(spec, settings.style_lora_strength):
            yield "STYLE_LORA_PATH" if name == "phanmovie" else "STYLE_LORA_MAP", filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", choices=sorted(WORKFLOWS), help="default: all workflows")
    parser.add_argument("--temporal", action="store_true", help="include optional DFR temporal upscaling")
    args = parser.parse_args()
    settings = get_settings()
    selected = [args.workflow] if args.workflow else sorted(WORKFLOWS)
    paths = dict.fromkeys(pair for wf in selected for pair in checkpoints(settings, wf, temporal=args.temporal))
    missing = 0
    for field, filename in paths:
        path = Path(filename)
        try:
            ready = path.is_file() and path.stat().st_size > 0
        except OSError:
            ready = False
        print(f"{'ok' if ready else 'missing'} PHANMOVIE_{field}  {filename or '(unset)'}")
        missing += not ready
    return int(missing > 0)


if __name__ == "__main__":
    raise SystemExit(main())
