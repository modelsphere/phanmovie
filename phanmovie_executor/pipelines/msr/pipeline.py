"""MSR two-stage pipeline: dev transformer + MSR LoRA, guided multi-reference.

Recipe (the ComfyUI MSR two-stage dev workflow, run on the backend's default dev
transformer):

    stage 1  MSR LoRA, half resolution, guided CFG, LTX2Scheduler sigmas
    stage 2  MSR LoRA + distilled LoRA, target resolution, no CFG, low-noise
             refinement sigmas

Both stages re-attach the same reference guide at their own latent resolution:
stage 2's guide is re-encoded at the upscaled size, exactly like the two guide
nodes in the sample workflow. Audio references are attached to the audio
sequence of both stages.

The reference slots are *conditioning tokens*: they are appended to the latent
sequence and dropped again after denoising (``clear_conditioning``), so the
decoded video never contains them and no explicit "crop guides" step is needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from phanmovie_executor.pipelines.msr.guide import (
    ReferenceImage,
    build_audio_reference_item,
    build_video_guide_items,
    check_reference_budget,
    estimate_reference_tokens,
    slot_order,
    validate_audio_layout,
    validate_reference_layout,
)
from phanmovie_executor.pipelines.msr.msr_lora import MSRLora

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MSRRequest:
    """Everything one MSR job needs, already resolved to local paths."""

    prompt: str
    negative_prompt: str
    references: Sequence[ReferenceImage]
    audio_paths: Sequence[tuple[int, str]]  # (slot_id, local audio/video path)
    height: int
    width: int
    #: ``None`` lets the duration head pick the length (LTX 2.5 checkpoints ship one).
    num_frames: int | None
    fps: float
    seed: int
    num_inference_steps: int
    video_guidance: Any   # MultiModalGuiderParams
    audio_guidance: Any   # MultiModalGuiderParams
    stage_2_sigmas: Sequence[float]
    reference_frames: int
    reference_strength: float
    audio_reference_strength: float = 1.0
    enhance_prompt: bool = False
    #: Optional ``callable(stage: str) -> None`` invoked at stage boundaries
    #: (``stage_1`` / ``stage_2`` / ``decode``). The supervisor's status file
    #: writer hooks in here so the web UI can show fine-grained progress.
    callback: Any | None = None


class MSRTwoStagesPipeline:
    """Two-stage MSR generation with the dev transformer."""

    def __init__(
        self,
        *,
        model_paths: Any,
        msr: MSRLora,
        loras: Sequence[Any],
        distilled_lora: Sequence[Any],
        spatial_upsampler_path: str,
        device: torch.device,
        offload_mode: Any,
        alloc_trim_strategy: Any,
        style_lora: Sequence[Any] = (),
    ) -> None:
        from phanmovie_executor.pipelines.diffusion import DiffusionStage
        from phanmovie_executor.models.audio import AudioConditioner, AudioDecoder
        from phanmovie_executor.pipelines.images import ImageConditioner
        from phanmovie_executor.pipelines.prompts import prompt_encoder
        from phanmovie_executor.models.duration import DurationPredictor
        from phanmovie_executor.models.upsampling import UpscaleVideo
        from phanmovie_executor.pipelines.video import VideoDecoder

        self.device = device
        self.dtype = torch.bfloat16
        self.msr = msr
        self._style_loras = tuple(style_lora)
        self._task_loras = tuple(loras)
        self._distilled_loras = tuple(distilled_lora)
        self.duration_predictor = DurationPredictor.from_checkpoint(
            model_paths.duration_head_path, self.dtype, device
        )

        blocks = {"registry": None, "alloc_trim_strategy": alloc_trim_strategy}
        self.prompt_encoder = prompt_encoder(
            model_paths, self.dtype, device, offload_mode=offload_mode, **blocks
        )
        self.image_conditioner = ImageConditioner(model_paths.video_vae(), self.dtype, device)
        self.audio_conditioner = AudioConditioner(model_paths.audio_vae(), self.dtype, device)
        self.upsampler = UpscaleVideo(
            model_paths.video_vae(), spatial_upsampler_path, self.dtype, device
        )
        self.video_decoder = VideoDecoder(model_paths.video_vae(), self.dtype, device, **blocks)
        self.audio_decoder = AudioDecoder(model_paths.audio_vae(), self.dtype, device)

        stage_1_loras = (*self._style_loras, *self._task_loras)
        stage_2_loras = (*stage_1_loras, *self._distilled_loras)
        self.stage_1 = DiffusionStage.from_checkpoint(
            model_paths.transformer(),
            self.dtype,
            device,
            loras=stage_1_loras,
            offload_mode=offload_mode,
            **blocks,
        )
        self.stage_2 = DiffusionStage.from_checkpoint(
            model_paths.transformer(),
            self.dtype,
            device,
            loras=stage_2_loras,
            offload_mode=offload_mode,
            **blocks,
        )
        self.video_scale_factors = self.stage_1.video_scale_factors

    # ---------- helpers ----------

    def _emit(self, req: MSRRequest, stage: str) -> None:
        """Forward a stage transition to the optional callback.

        Callbacks write to files / sockets that the supervisor watches; they
        must never crash the pipeline, so any error is logged and swallowed.
        """
        cb = req.callback
        if cb is None:
            return
        try:
            cb(stage)
        except Exception:
            logger.exception("stage callback failed for stage=%s", stage)

    def _latent_hw(self, pixel_height: int, pixel_width: int) -> tuple[int, int]:
        return (
            pixel_height // self.video_scale_factors.height,
            pixel_width // self.video_scale_factors.width,
        )

    def _encode_audio_reference(self, path: str) -> torch.Tensor:
        from phanmovie_executor.pipelines.media_inputs import decode_audio_from_file

        audio = decode_audio_from_file(path, self.device)
        if audio is None:
            raise ValueError(f"no audio stream found in {path}")
        return self.audio_conditioner(audio.waveform, audio.sampling_rate)

    def _audio_conditionings(self, req: MSRRequest, audio_latents: dict[int, torch.Tensor]):
        from phanmovie_executor.pipelines.latents import AudioPatchifier

        num_image_slots = len(slot_order(req.references))
        patchifier = AudioPatchifier()
        items = [
            build_audio_reference_item(
                slot_id=slot_id,
                latent=latent,
                num_image_slots=num_image_slots,
                msr=self.msr,
                patchifier=patchifier,
                strength=req.audio_reference_strength,
            )
            for slot_id, latent in sorted(audio_latents.items())
        ]

        def make(_chunk):
            return list(items)

        return make

    def _video_conditionings(self, req: MSRRequest):
        """Chunk factory that re-encodes the reference guide at the chunk's latent size.

        The factory runs once per stage, after a possible spatial upsample, so the
        guide always matches the stage's latent grid — the same reason the sample
        workflow has two guide nodes.
        """

        def make(chunk):
            if chunk.video is None:
                return []

            def encode(encoder):
                return build_video_guide_items(
                    references=req.references,
                    encoder=encoder,
                    latent_width=chunk.video.shape[-1],
                    latent_height=chunk.video.shape[-2],
                    scale_factors=self.video_scale_factors,
                    reference_frames=req.reference_frames,
                    strength=req.reference_strength,
                    msr=self.msr,
                    device=chunk.video.device,
                    dtype=chunk.video.dtype,
                )

            return self.image_conditioner(encode)

        return make

    def _log_guide_budget(self, req: MSRRequest, pixel_height: int, pixel_width: int) -> None:
        latent_h, latent_w = self._latent_hw(pixel_height, pixel_width)
        tokens = estimate_reference_tokens(
            len(slot_order(req.references)),
            latent_w,
            latent_h,
            self.video_scale_factors,
            req.reference_frames,
        )
        logger.info(
            "[MSR] guide at %dx%d: %d slots x %d frames -> ~%d tokens",
            pixel_width,
            pixel_height,
            len(slot_order(req.references)),
            req.reference_frames,
            tokens,
        )
        check_reference_budget(self.msr, tokens)

    # ---------- run ----------

    @torch.inference_mode()
    def __call__(self, req: MSRRequest) -> Any:
        from phanmovie_executor.models.sampling import GaussianNoiser, flow_sigmas
        from phanmovie_executor.pipelines.tiling import AUTO_TILING
        from phanmovie_executor.pipelines.chunks import (
            ChunkConfig,
            denoise_chunks,
            generate_uniform_chunks,
            replace_audio_conditionings,
            replace_video_conditionings,
            spatially_upsample_chunks,
        )
        from phanmovie_executor.pipelines.geometry import trim_audio_to_video_duration
        from phanmovie_executor.pipelines.geometry import require_num_frames_source, resolve_num_frames
        from phanmovie_executor.pipelines.guidance import GuidedDenoiser
        from phanmovie_executor.pipelines.tiling import ensure_tiling_config
        from phanmovie_executor.pipelines.geometry import VideoPixelShape
        from phanmovie_executor.pipelines.geometry import PipelineOutput, VideoAudio, assert_resolution, snap_frames_to_grid

        validate_reference_layout(req.references)
        audio_slots = [slot for slot, _ in req.audio_paths]
        validate_audio_layout(audio_slots, req.references, self.msr)
        if len(set(audio_slots)) != len(audio_slots):
            raise ValueError("each audio reference slot may be used at most once")
        assert_resolution(height=req.height, width=req.width, is_two_stage=True)

        generator = torch.Generator(device=self.device).manual_seed(req.seed)
        noiser = GaussianNoiser(generator=generator)

        ctx_p, ctx_n = self.prompt_encoder(
            [req.prompt, req.negative_prompt],
            enhance_first_prompt=req.enhance_prompt,
            enhance_static_cache=False,
        )
        v_context_p, a_context_p = ctx_p.video_encoding, ctx_p.audio_encoding
        # Stage 1 uses the negative context for CFG; stage 2 (cfg=1) ignores it.
        v_context_n, a_context_n = ctx_n.video_encoding, ctx_n.audio_encoding

        require_num_frames_source(req.num_frames, self.duration_predictor)
        resolved_frames = resolve_num_frames(
            req.num_frames,
            self.duration_predictor,
            video_encoding=v_context_p,
            audio_encoding=a_context_p,
            frame_rate=req.fps,
        )
        num_frames = snap_frames_to_grid(resolved_frames, self.video_scale_factors)
        chunk_config = ChunkConfig(chunk_pixel_frames=num_frames, next_video_carry_frames=0)

        tiling_config = ensure_tiling_config(
            AUTO_TILING,
            vae_checkpoint_path=self.video_decoder.checkpoint_path,
            video_shape=VideoPixelShape(
                batch=1, frames=num_frames, height=req.height, width=req.width, fps=req.fps
            ),
            device=self.device,
        )

        audio_latents = {
            slot_id: self._encode_audio_reference(path)
            for slot_id, path in sorted(req.audio_paths)
        }
        audio_make = self._audio_conditionings(req, audio_latents)

        stage_1_h, stage_1_w = req.height // 2, req.width // 2
        self._log_guide_budget(req, stage_1_h, stage_1_w)

        target = VideoPixelShape(
            batch=1, frames=num_frames, height=stage_1_h, width=stage_1_w, fps=req.fps
        )
        chunks = generate_uniform_chunks(
            target=target,
            context=VideoAudio(video=v_context_p, audio=a_context_p),
            device=self.device,
            dtype=self.dtype,
            config=chunk_config,
            video_scale_factors=self.video_scale_factors,
        )
        chunks = replace_video_conditionings(chunks, self._video_conditionings(req))
        chunks = replace_audio_conditionings(chunks, audio_make)

        latent_frames = (num_frames - 1) // self.video_scale_factors.time + 1
        stage_1_latent_h, stage_1_latent_w = self._latent_hw(stage_1_h, stage_1_w)
        sigmas_1 = flow_sigmas(
            req.num_inference_steps, latent_frames * stage_1_latent_h * stage_1_latent_w
        ).to(self.device)
        logger.info("[MSR] stage 1: %dx%d, %d steps", stage_1_w, stage_1_h, req.num_inference_steps)
        self._emit(req, "stage_1")

        chunks = denoise_chunks(
            chunks,
            self.stage_1,
            sigmas=sigmas_1,
            noiser=noiser,
            fps=req.fps,
            denoiser=GuidedDenoiser(
                video_guider=_guider(req.video_guidance, v_context_n),
                audio_guider=_guider(req.audio_guidance, a_context_n),
            ),
        )

        chunks = spatially_upsample_chunks(chunks, self.upsampler)
        chunks = replace_video_conditionings(chunks, self._video_conditionings(req))
        chunks = replace_audio_conditionings(chunks, audio_make)

        sigmas_2 = torch.tensor(req.stage_2_sigmas, dtype=torch.float32, device=self.device)
        logger.info(
            "[MSR] stage 2: %dx%d, sigmas=%s", req.width, req.height, list(req.stage_2_sigmas)
        )
        self._emit(req, "stage_2")
        chunks = denoise_chunks(
            chunks,
            self.stage_2,
            sigmas=sigmas_2,
            noiser=noiser,
            fps=req.fps,
        )

        self._emit(req, "decode")
        # MSR plans one chunk spanning the snapped clip, with no overlap to stitch.
        # Decode its tiles lazily instead of joining every decoded tile on the GPU.
        chunk = next(chunks)
        audio = trim_audio_to_video_duration(
            self.audio_decoder(chunk.audio), num_frames=num_frames, playback_fps=req.fps,
        )
        return PipelineOutput(
            video=self.video_decoder(chunk.video, tiling_config, generator),
            audio=audio,
            num_frames=num_frames,
            tiling_config=tiling_config,
        )


def _guider(params: Any, negative_context: torch.Tensor) -> Any:
    from phanmovie_executor.pipelines.guidance import MultiModalGuider

    return MultiModalGuider(params=params, negative_context=negative_context)
