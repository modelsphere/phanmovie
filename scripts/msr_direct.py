"""Direct (server-less) harness for the MSR pipeline — dev only.

    CUDA_VISIBLE_DEVICES=0 python3 scripts/msr_direct.py --height 256 --width 256 --frames 9

Prints the resolved request and writes /tmp/msr_direct.mp4.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from phanmovie_executor.pipelines.msr.guide import ReferenceImage  # noqa: E402
from phanmovie_executor.pipelines.msr.msr_lora import load_msr_lora  # noqa: E402
from phanmovie_executor.pipelines.msr.pipeline import MSRRequest, MSRTwoStagesPipeline  # noqa: E402

from app.config import get_settings  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", action="append", default=[])
    p.add_argument("--background", default=None)
    p.add_argument("--audio1", default=None)
    p.add_argument("--audio2", default=None)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--frames", type=int, default=9)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--reference-frames", type=int, default=25)
    p.add_argument("--out", default="/tmp/msr_direct.mp4")
    args = p.parse_args()

    from phanmovie_executor.pipelines.options import ModelPaths, Adapter

    from phanmovie_executor.pipelines.msr.run import _generate_and_encode, _guider_params

    config = get_settings()
    model_paths = ModelPaths(
        transformer_path=config.transformer_path,
        text_encoder_path=config.text_encoder_path,
        video_vae_path=config.video_vae_path,
        audio_vae_path=config.audio_vae_path,
        duration_head_path=config.duration_head_path,
    )
    msr_path = config.msr_lora
    device = torch.device("cuda")
    msr = load_msr_lora(msr_path)
    video, audio = _guider_params(
        video_cfg=3.0, video_stg=0.0, video_rescale=0.0, audio_cfg=7.0, audio_stg=0.0, audio_rescale=0.0
    )

    pipe = MSRTwoStagesPipeline(
        model_paths=model_paths,
        msr=msr,
        loras=[Adapter(msr_path, 1.0)],
        distilled_lora=[Adapter(config.distilled_lora_path, 1.0)],
        spatial_upsampler_path=config.spatial_upsampler_path,
        device=device,
        offload_mode="none",
        alloc_trim_strategy="trim",
    )

    refs = [ReferenceImage(path=img, is_background=False) for img in args.image]
    if args.background:
        refs.append(ReferenceImage(path=args.background, is_background=True))
    audio_paths = [(slot, path) for slot, path in ((1, args.audio1), (2, args.audio2)) if path]

    req = MSRRequest(
        prompt="The man from Image 1 stands next to the woman from Image 2 in a dim room.",
        negative_prompt="blurry, low quality, distorted",
        references=refs,
        audio_paths=audio_paths,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        fps=24.0,
        seed=1234,
        num_inference_steps=args.steps,
        video_guidance=video,
        audio_guidance=audio,
        stage_2_sigmas=[0.909375, 0.725, 0.421875, 0.0],
        reference_frames=args.reference_frames,
        reference_strength=1.0,
    )
    print(f"[direct] refs={refs} audio={audio_paths}")
    _generate_and_encode(pipe, req, args.out)
    print(f"[direct] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
