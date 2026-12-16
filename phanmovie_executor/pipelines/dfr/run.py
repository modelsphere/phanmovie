"""DFR command-line entry point with pixel-tail buffering."""
import logging

import torch

from phanmovie_executor.pipelines.tiling import AUTO_TILING, get_video_chunks_number
from phanmovie_executor.pipelines.options import LoraAction, resolve_existing_path, workflow_parser
from phanmovie_executor.pipelines.media_output import encode_video

from .pipeline import TailBufferedDFRPipeline


def add_dfr_cli_args(parser):
    parser.add_argument("--detailing-lora", action=LoraAction, nargs="+", required=True)
    parser.add_argument("--temporal-upsampler-path", type=resolve_existing_path)
    parser.add_argument("--temporal-upscalings", choices=(0, 1, 2), type=int, default=0)
    parser.add_argument("--spatial-upscalings", choices=(1, 2), type=int, default=1)
    return parser


@torch.inference_mode()
def main():
    logging.basicConfig(level=logging.INFO)
    parser = add_dfr_cli_args(workflow_parser(distilled=True))
    args = parser.parse_args()
    pipeline = build_pipeline(args)
    generate(pipeline, args)


def build_pipeline(args):
    return TailBufferedDFRPipeline(
        model_paths=args.model_paths,
        spatial_upsampler_path=args.spatial_upsampler_path,
        loras=tuple(args.lora) if args.lora else (),
        detailing_lora=args.detailing_lora,
        quantization=args.quantization,
        compilation_config=args.compile,
        offload_mode=args.offload_mode,
        prompt_enhancer_gemma_root=args.prompt_enhancer_gemma_root,
        diffvae_optimization=args.diffvae_optimization,
        temporal_upsampler_path=args.temporal_upsampler_path,
    )


@torch.inference_mode()
def generate(pipeline, args, video_marker=None, audio_marker=None):
    result = pipeline(
        prompt=args.prompt, seed=args.seed, height=args.height, width=args.width,
        num_frames=args.num_frames, frame_rate=args.frame_rate, images=args.images,
        tiling_config=AUTO_TILING, enhance_prompt=args.enhance_prompt,
        enhance_static_cache=args.enhance_static_cache,
        temporal_upscalings=args.temporal_upscalings,
        spatial_upscalings=args.spatial_upscalings,
    )
    encode_video(
        video=result.video, fps=int(args.frame_rate * 2**args.temporal_upscalings),
        audio=result.audio, output_path=args.output_path,
        video_chunks_number=get_video_chunks_number(result.num_frames, result.tiling_config),
        video_marker=video_marker, audio_marker=audio_marker,
    )


if __name__ == "__main__":
    main()
