"""Reuse upstream DFR orchestration and the backend's native MSR guides.

Stage 1 generates video, audio AND DFR keyframes with reference conditioning.
The original stage-1 audio remains the shipped audio. Stage 2 defaults to only
style + detailing LoRAs; opt-in MSR re-encodes references at full resolution.
"""
from types import SimpleNamespace

import torch

from phanmovie_executor.pipelines.msr.pipeline import MSRTwoStagesPipeline
from phanmovie_executor.pipelines.msr.guide import validate_reference_layout, validate_audio_layout
from app.config import parse_unit_strength
from .stage import ReferenceStage, stage_2_reference_request


class DFRMSRPipeline(MSRTwoStagesPipeline):
    def __init__(self, *, model_paths, msr, loras, style_lora,
                 detailing_lora, spatial_upsampler_path, device,
                 offload_mode, alloc_trim_strategy, msr_stage_2=0.0):
        from phanmovie_executor.pipelines.dfr.pipeline import TailBufferedDFRPipeline
        from phanmovie_executor.models.audio import AudioConditioner

        self.device, self.dtype, self.msr = device, torch.bfloat16, msr
        self.msr_stage_2 = parse_unit_strength(msr_stage_2, "msr_stage_2")
        self.dfr = TailBufferedDFRPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=spatial_upsampler_path,
            loras=list(style_lora), detailing_lora=list(detailing_lora),
            device=device, offload_mode=offload_mode,
            alloc_trim_strategy=alloc_trim_strategy,
        )
        # DFR normally carries user LoRAs into detailing. Keep MSR separate so
        # the default experiment measures stage-1-only reference injection.
        self.dfr.stage = self.dfr.stage.with_loras((*style_lora, *loras))
        if self.msr_stage_2 > 0:
            self.dfr.stage_detailing = self.dfr.stage_detailing.with_loras(
                (*style_lora, *loras, *self.dfr._detailing_lora)
            )
        self.video_scale_factors = self.dfr.stage.video_scale_factors
        self.image_conditioner = self.dfr.image_conditioner
        self.audio_conditioner = AudioConditioner(model_paths.audio_vae(), self.dtype, device)

    @torch.inference_mode()
    def __call__(self, req):
        validate_reference_layout(req.references)
        slots = [slot for slot, _ in req.audio_paths]
        validate_audio_layout(slots, req.references, self.msr)
        if len(slots) != len(set(slots)):
            raise ValueError("duplicate audio reference slot")
        audio_latents = {slot: self._encode_audio_reference(path) for slot, path in req.audio_paths}
        audio_items = self._audio_conditionings(req, audio_latents)(None)
        video_factory = self._video_conditionings(req)

        def video_items(latent):
            return video_factory(SimpleNamespace(video=latent))

        stage_2_video_items = None
        stage_2_audio_items = ()
        if self.msr_stage_2 > 0:
            detail_req = stage_2_reference_request(req, self.msr_stage_2)
            detail_factory = self._video_conditionings(detail_req)

            def stage_2_video_items(latent):
                return detail_factory(SimpleNamespace(video=latent))

            stage_2_audio_items = self._audio_conditionings(detail_req, audio_latents)(None)

        self._log_guide_budget(req, req.height // 2, req.width // 2)
        if self.msr_stage_2:
            self._log_guide_budget(req, req.height, req.width)
        base, detail = self.dfr.stage, self.dfr.stage_detailing
        decoder = self.dfr.video_decoder

        class Decoder:
            def __getattr__(self, name):
                return getattr(decoder, name)

            def __call__(_, *args, **kwargs):
                self._emit(req, "decode")
                return decoder(*args, **kwargs)

        self.dfr.stage = ReferenceStage(
            base, video_items=video_items, audio_items=audio_items,
            callback=lambda: self._emit(req, "stage_1"),
        )
        self.dfr.stage_detailing = ReferenceStage(
            detail, video_items=stage_2_video_items,
            audio_items=stage_2_audio_items,
            callback=lambda: self._emit(req, "stage_2"),
        )
        self.dfr.video_decoder = Decoder()
        try:
            return self.dfr(
                prompt=req.prompt, seed=req.seed, height=req.height, width=req.width,
                frame_rate=req.fps, num_frames=req.num_frames, images=[],
                spatial_upscalings=1, temporal_upscalings=0,
                enhance_prompt=req.enhance_prompt,
            )
        finally:
            self.dfr.stage, self.dfr.stage_detailing = base, detail
            self.dfr.video_decoder = decoder
