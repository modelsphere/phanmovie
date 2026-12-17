"""Prepare the distilled backbone and its detailing pass for DFR generation."""

import torch
from phanmovie_executor.pipelines.dfr.refinement import run_one_temporal_round, run_spatial_epilogue
from safetensors import safe_open

from phanmovie_executor.models.sampling import GaussianNoiser, ancestral_sampler_kwargs
from phanmovie_executor.models.upsampling import UpscaleVideo
from phanmovie_executor.pipelines.conditioning import (
    assert_stage_supports_generated_keyframes,
    decode_keyframes_from_slots,
)
from phanmovie_executor.pipelines.diffusion import DiffusionStage
from phanmovie_executor.pipelines.geometry import (
    DEFAULT_AUTO_DURATION,
    DISTILLED_SIGMAS,
    STAGE_2_DISTILLED_SIGMAS,
    PipelineOutput,
    VideoPixelShape,
    assert_resolution,
    require_num_frames_source,
    resolve_canvas,
    resolve_num_frames,
    trim_audio_to_video_duration,
    trim_video_to_requested_frames,
)
from phanmovie_executor.pipelines.model_blocks import ModelBlocks
from phanmovie_executor.pipelines.options import Adapter
from phanmovie_executor.pipelines.tiling import AUTO_TILING, ensure_tiling_config

from .passes import denoise_stage1, denoise_stage2


class DFRGeneration(ModelBlocks):
    def __init__(
        self,
        model_paths,
        spatial_upsampler_path,
        loras,
        detailing_lora,
        temporal_upsampler_path=None,
        *,
        quantization=None,
        compilation_config=None,
        offload_mode="none",
        alloc_trim_strategy="trim",
        **options,
    ):
        if not detailing_lora:
            raise ValueError("DFR requires a detailing LoRA")
        self._detailing_lora = tuple(
            Adapter(adapter.path, 0.5)
            for adapter in detailing_lora
        )
        with safe_open(self._detailing_lora[0].path, framework="pt") as adapter:
            self._detailing_downscale = int(
                (adapter.metadata() or {}).get("reference_downscale_factor", 1)
            )
        super().__init__(
            model_paths,
            spatial_upsampler_path,
            offload_mode=offload_mode,
            alloc_trim_strategy=alloc_trim_strategy,
            **options,
        )
        self.temporal_upsampler = (
            UpscaleVideo(
                model_paths.video_vae(),
                temporal_upsampler_path,
                self.dtype,
                self.device,
            )
            if temporal_upsampler_path
            else None
        )
        self._user_loras = tuple(loras)
        self.stage = DiffusionStage.from_checkpoint(
            model_paths.transformer(),
            self.dtype,
            self.device,
            loras=self._user_loras,
            registry=self.registry,
            quantization=quantization,
            compilation_config=compilation_config,
            offload_mode=offload_mode,
            alloc_trim_strategy=alloc_trim_strategy,
            active_weights={},
        )
        self.stage_detailing = self.stage.with_loras(
            self._user_loras + self._detailing_lora
        )

    def _ancestral(self, seed, offset):
        return ancestral_sampler_kwargs(seed, self.dtype, offset)

    def __call__(
        self,
        *,
        prompt,
        seed,
        height,
        width,
        frame_rate,
        images,
        num_frames=DEFAULT_AUTO_DURATION,
        temporal_upscalings=0,
        spatial_upscalings=1,
        tiling_config=AUTO_TILING,
        decode_device_fn=None,
        enhance_prompt=False,
        enhance_static_cache=False,
        stage_1_sigmas=DISTILLED_SIGMAS,
        stage_2_sigmas=STAGE_2_DISTILLED_SIGMAS,
    ):
        if spatial_upscalings not in (1, 2) or temporal_upscalings not in (0, 1, 2):
            raise ValueError(
                "DFR supports one or two spatial passes and up to two temporal passes"
            )
        if temporal_upscalings and self.temporal_upsampler is None:
            raise ValueError("Temporal DFR refinement requires a temporal upsampler")
        assert_resolution(
            height=height,
            width=width,
            is_two_stage=True,
            divisor=32 * 2**spatial_upscalings,
        )
        require_num_frames_source(num_frames, self.duration_predictor)
        reference_stills = self.image_conditioner.load_conditionings(images)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        (context,) = self.prompt_encoder(
            [prompt],
            enhance_first_prompt=enhance_prompt,
            enhance_static_cache=enhance_static_cache,
            enhance_prompt_image=images[0].path if images else None,
        )
        requested = resolve_num_frames(
            num_frames,
            self.duration_predictor,
            video_encoding=context.video_encoding,
            audio_encoding=context.audio_encoding,
            frame_rate=frame_rate,
        )
        canvas, _, positions = resolve_canvas(requested)
        assert_stage_supports_generated_keyframes(self.stage)
        scale = 2**spatial_upscalings
        shape = VideoPixelShape(1, canvas, height // scale, width // scale, frame_rate)
        common = dict(
            image_conditioner=self.image_conditioner,
            images=reference_stills,
            video_context=context.video_encoding,
            audio_context=context.audio_encoding,
            dtype=self.dtype,
            device=self.device,
        )
        noiser = GaussianNoiser(rng)
        try:
            base = denoise_stage1(
                stage=self.stage,
                positions=positions,
                video_shape=shape,
                sigmas=stage_1_sigmas,
                noiser=noiser,
                **common,
                **self._ancestral(seed, 10000),
            )
            audio = base.audio_state.latent.detach().clone()
            shape = shape._replace(width=2 * shape.width, height=2 * shape.height)
            detail = denoise_stage2(
                stage=self.stage_detailing,
                upsampler=self.upsampler,
                video_shape=shape,
                keyframes=base.keyframes,
                half_res_reference=base.video_state.latent[:1].detach().clone(),
                downscale_factor=self._detailing_downscale,
                audio_latent=audio,
                sigmas=stage_2_sigmas,
                noiser=noiser,
                **common,
                **self._ancestral(seed, 20000),
            )
            video, keys = detail.video_state, detail.keyframes
            seams = []
            rounds = dict(
                audio_latent=audio,
                source_duration=canvas / frame_rate,
                seed=seed,
                temporal_scale=8,
                **common,
            )
            for i in range(1, temporal_upscalings + 1):
                if not keys:
                    raise RuntimeError(
                        "Missing keyframes for the temporal refinement pass"
                    )
                shape = shape._replace(frames=2 * shape.frames - 1, fps=2 * shape.fps)
                video, keys, seams = run_one_temporal_round(
                    round_idx=i,
                    stage=self.stage,
                    temporal_upsampler=self.temporal_upsampler,
                    video_state=video,
                    keyframes=keys,
                    video_shape=shape,
                    noiser=noiser,
                    sigmas=DISTILLED_SIGMAS[4:].float(),
                    **rounds,
                )
            if spatial_upscalings == 2:
                stage = self.stage_detailing
                shape = shape._replace(width=width, height=height)
                result = run_spatial_epilogue(
                    stage=stage,
                    upsampler=self.upsampler,
                    video_decoder=self.video_decoder,
                    video_state=video,
                    keyframes=keys,
                    video_shape=shape,
                    temporal_upscalings=temporal_upscalings,
                    last_window_seams=seams,
                    sigmas=stage_2_sigmas,
                    downscale_factor=self._detailing_downscale,
                    **rounds,
                    **self._ancestral(seed, 30000),
                )
                video, keys = result.video_state, result.keyframes
        finally:
            self.stage.release_transformer()

        latent, frames = trim_video_to_requested_frames(
            video.latent,
            canvas_frames=shape.frames,
            requested_frames=requested,
            temporal_upscalings=temporal_upscalings,
            temporal_scale=8,
        )
        shape = shape._replace(frames=frames)
        keyframes = decode_keyframes_from_slots(
            torch.cat(list(keys.values()), dim=2), list(keys), frames
        )
        tiling = ensure_tiling_config(
            tiling_config,
            vae_checkpoint_path=self.video_decoder.checkpoint_path,
            video_shape=shape,
            diffvae_optimization=self.video_decoder.diffvae_optimization,
            device=self.device,
            keyframes=keyframes is not None,
        )
        pixels = self.video_decoder(
            latent, tiling, rng, keyframes=keyframes, device_fn=decode_device_fn
        )
        sound = trim_audio_to_video_duration(
            self.audio_decoder(audio), num_frames=frames, playback_fps=shape.fps
        )
        return PipelineOutput(pixels, sound, frames, tiling)
