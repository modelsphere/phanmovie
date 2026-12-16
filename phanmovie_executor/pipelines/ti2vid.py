"""Text, first-frame and first/last-frame generation with the Dev checkpoint."""

import logging

import torch
from phanmovie_executor.pipelines.tiling import AUTO_TILING
from phanmovie_executor.pipelines.chunks import (
    chunk_config_from_args,
    ChunkConfig,
    decode_chunks,
    denoise_chunks,
    generate_uniform_chunks,
    spatially_upsample_chunks,
)
from phanmovie_executor.pipelines.chunks import (
    assert_image_frames_in_clip,
    image_conditionings_for_chunk,
    images_for_chunk,
)
from phanmovie_executor.pipelines.tiling import ensure_tiling_config
from phanmovie_executor.pipelines.media_output import (
    encode_media_segments,
    resolve_hdr_color_space,
    vae_dtype_for_hdr,
)

from phanmovie_executor.models.sampling import GaussianNoiser, flow_sigmas
from phanmovie_executor.pipelines.conditioning import assert_generated_keyframes_request
from phanmovie_executor.pipelines.diffusion import DiffusionStage
from phanmovie_executor.pipelines.geometry import (
    STAGE_2_DISTILLED_SIGMAS,
    VideoAudio,
    VideoPixelShape,
    assert_resolution,
    require_num_frames_source,
    resolve_num_frames,
    snap_frames_to_grid,
)
from phanmovie_executor.pipelines.guidance import GuidedDenoiser
from phanmovie_executor.pipelines.model_blocks import ModelBlocks
from phanmovie_executor.pipelines.options import workflow_parser
from phanmovie_executor.pipelines.resident_two_stages import _guider


class TwoStageGeneration(ModelBlocks):
    def __init__(self, args):
        paths = args.model_paths
        super().__init__(
            paths,
            args.spatial_upsampler_path,
            diffvae_optimization=args.diffvae_optimization,
            offload_mode=args.offload_mode,
            prompt_enhancer_gemma_root=args.prompt_enhancer_gemma_root,
        )
        adapters = tuple(args.lora or ())

        def stage(loras):
            return DiffusionStage.from_checkpoint(
                paths.transformer(),
                self.dtype,
                self.device,
                registry=self.registry,
                loras=loras,
                quantization=args.quantization,
                compilation_config=args.compile,
                offload_mode=args.offload_mode,
            )

        self.stage_1 = stage(adapters)
        self.stage_2 = stage(adapters + tuple(args.distilled_lora or ()))

    @torch.inference_mode()
    def run(self, args):
        assert_resolution(height=args.height, width=args.width, is_two_stage=True)
        require_num_frames_source(args.num_frames, self.duration_predictor)
        slots = getattr(args, "num_generated_keyframes", 0)
        decode_slots = getattr(args, "decode_with_keyframes", False)
        assert_generated_keyframes_request(decode_slots, slots, self.stage_1)
        hdr = resolve_hdr_color_space(images=args.images, hdr=args.hdr)
        vae_dtype = vae_dtype_for_hdr(hdr, self.dtype)
        images = self.image_conditioner.load_conditionings(args.images, hdr)
        generator = torch.Generator(device=self.device).manual_seed(args.seed)
        pos, neg = self.prompt_encoder(
            [args.prompt, args.negative_prompt],
            enhance_first_prompt=args.enhance_prompt,
            enhance_static_cache=args.enhance_static_cache,
            enhance_prompt_image=args.images[0].path if args.images else None,
        )
        frames = snap_frames_to_grid(
            resolve_num_frames(
                args.num_frames,
                self.duration_predictor,
                video_encoding=pos.video_encoding,
                audio_encoding=pos.audio_encoding,
                frame_rate=args.frame_rate,
            )
        )
        assert_image_frames_in_clip(images, frames)

        def image_guides(chunk):
            if chunk.video is None or not images_for_chunk(chunk, images):
                return []
            return self.image_conditioner(
                lambda encoder: image_conditionings_for_chunk(
                    chunk, images=images, video_encoder=encoder
                )
            )

        layout = chunk_config_from_args(args) or ChunkConfig(
            chunk_pixel_frames=frames, next_video_carry_frames=0
        )
        fps = args.frame_rate
        tiling = ensure_tiling_config(
            AUTO_TILING,
            vae_checkpoint_path=self.video_decoder.checkpoint_path,
            video_shape=VideoPixelShape(
                1, min(frames, layout.chunk_pixel_frames), args.height, args.width, fps
            ),
            diffvae_optimization=self.video_decoder.diffvae_optimization,
            device=self.device,
            keyframes=decode_slots,
            vae_dtype=vae_dtype,
        )
        chunks = generate_uniform_chunks(
            target=VideoPixelShape(1, frames, args.height // 2, args.width // 2, fps),
            context=VideoAudio(video=pos.video_encoding, audio=pos.audio_encoding),
            dtype=self.dtype,
            device=self.device,
            video_scale_factors=self.stage_1.video_scale_factors,
            config=layout,
            generated_keyframes=slots,
            make_video_conditionings=image_guides,
        )
        noiser = GaussianNoiser(generator)
        guidance = GuidedDenoiser(
            video_guider=_guider(
                args, "video", args.a2v_guidance_scale, neg.video_encoding
            ),
            audio_guider=_guider(
                args, "audio", args.v2a_guidance_scale, neg.audio_encoding
            ),
        )
        coarse = denoise_chunks(
            chunks,
            self.stage_1,
            sigmas=flow_sigmas(args.num_inference_steps).to(self.device),
            noiser=noiser,
            fps=fps,
            max_batch_size=args.max_batch_size,
            denoiser=guidance,
        )
        fine = denoise_chunks(
            spatially_upsample_chunks(coarse, self.upsampler),
            self.stage_2,
            sigmas=STAGE_2_DISTILLED_SIGMAS.to(self.device, torch.float32),
            noiser=noiser,
            fps=fps,
            freeze_audio=not getattr(args, "refine_audio", False),
        )
        segments = decode_chunks(
            fine,
            self.video_decoder,
            self.audio_decoder,
            fps=fps,
            tiling_config=tiling,
            dtype=vae_dtype,
            generator=generator,
            keyframes=decode_slots,
        )
        encode_media_segments(
            segments,
            fps=fps,
            output_path=args.output_path,
            color_space=hdr,
            video_chunks_number=None,
        )


def main():
    logging.basicConfig(level=logging.INFO)
    parser = workflow_parser()
    parser.add_argument("--num-generated-keyframes", type=int, default=0)
    parser.add_argument("--decode-with-keyframes", action="store_true")
    parser.add_argument("--chunked", action="store_true")
    for option in (
        "--chunk-pixel-frames",
        "--chunk-carry-frames",
        "--chunk-blend-frames",
    ):
        parser.add_argument(option, type=int)
    parser.add_argument("--refine-audio", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode():
        TwoStageGeneration(args).run(args)


if __name__ == "__main__":
    main()
