"""One Dev recipe per GPU pair, with CPU-offloaded text encoding on the denoising GPU."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
import logging
import time

import torch
from safetensors import safe_open

from phanmovie_executor.pipelines.guidance import MultiModalGuiderParams, MultiModalGuider
from phanmovie_executor.pipelines.tiling import AUTO_TILING, get_video_chunks_number
from phanmovie_executor.pipelines.geometry import VideoPixelShape
from phanmovie_executor.pipelines.options import workflow_parser
from phanmovie_executor.pipelines.video import VideoDecoder
from phanmovie_executor.pipelines.geometry import (STAGE_2_DISTILLED_SIGMAS, assert_resolution, create_initial_audio_latent, create_initial_video_latent, require_num_frames_source, resolve_num_frames)
from phanmovie_executor.pipelines.guidance import GuidedDenoiser, SimpleDenoiser
from phanmovie_executor.pipelines.tiling import ensure_tiling_config
from phanmovie_executor.pipelines.media_output import encode_video, resolve_hdr_color_space, vae_dtype_for_hdr
from phanmovie_executor.pipelines.geometry import ModalitySpec, VideoAudio

from phanmovie_executor.pipelines.diffusion import DiffusionStage
from phanmovie_executor.models.audio import AudioDecoder
from phanmovie_executor.models.duration import DurationPredictor
from phanmovie_executor.models.sampling import GaussianNoiser, flow_sigmas
from phanmovie_executor.models.upsampling import UpscaleVideo
from phanmovie_executor.pipelines.images import ImageConditioner, image_conditionings
from phanmovie_executor.pipelines.prompts import prompt_encoder
from phanmovie_executor.pipelines.msr.run import _write_stage

logger = logging.getLogger(__name__)


def parse_args(argv, transformer_path):
    parser = workflow_parser()
    return parser.parse_args(argv)


class ResidentDiffusionStage(DiffusionStage):
    # Use the upstream sampling loop with a context that keeps its transformer alive.
    def _transformer_ctx(self, **kwargs):
        return nullcontext(self.transformer)

    def load(self, device=None):
        self.transformer = self._build_transformer(device=device)
        return self


def _run_denoise(stage, *, width, height, frames, fps, device, dtype,
                 video_context, audio_context, conditionings, noise_scale,
                 video_latent=None, audio_latent=None, freeze_audio=False, **sampling):
    if video_latent is None:
        video_latent = create_initial_video_latent(
            pixel_shape=VideoPixelShape(batch=1, frames=frames, height=height, width=width, fps=fps),
            device=device, dtype=dtype, scale_factors=stage.video_scale_factors,
        )
    if audio_latent is None:
        audio_latent = create_initial_audio_latent(
            video_latent, fps=fps, video_scale_factors=stage.video_scale_factors,
        )
    # Frozen audio is clean context for stage two, so it gets zero noise.
    return stage(modalities=VideoAudio(
        video=ModalitySpec(
            latent=video_latent, conditioning_fps=fps, context=video_context,
            noise_scale=noise_scale, conditionings=conditionings,
        ),
        audio=ModalitySpec(
            latent=audio_latent, conditioning_fps=fps, context=audio_context,
            noise_scale=0.0 if freeze_audio else noise_scale, frozen=freeze_audio,
        ),
    ), **sampling)


def _distilled_forward(down, up, strength, module, inputs, output):
    return output + torch.nn.functional.linear(torch.nn.functional.linear(inputs[0], down), up) * strength


def _load_distilled_adapters(transformer, loras, device, dtype):
    adapters = []
    down_suffix = ".lora_A.weight"
    up_suffix = ".lora_B.weight"
    for lora in loras:
        with safe_open(lora.path, framework="pt", device="cpu") as file:
            keys = set(file.keys())
            downs = {key.removesuffix(down_suffix) for key in keys if key.endswith(down_suffix)}
            ups = {key.removesuffix(up_suffix) for key in keys if key.endswith(up_suffix)}
            if not downs or downs != ups or len(keys) != 2 * len(downs):
                raise ValueError(f"Unsupported Distilled LoRA keys in {lora.path}")
            for target in sorted(downs):
                layer = transformer.velocity_model.get_submodule(target.removeprefix("diffusion_model."))
                down = file.get_tensor(target + down_suffix)
                up = file.get_tensor(target + up_suffix)
                if not isinstance(layer, torch.nn.Linear) or layer.weight.shape != (up.shape[0], down.shape[1]) or down.shape[0] != up.shape[1]:
                    raise ValueError(f"Unexpected Distilled LoRA target {target}")
                adapters.append((
                    layer, partial(_distilled_forward, down.to(device, dtype), up.to(device, dtype), lora.strength)
                ))
    return adapters


@contextmanager
def _apply_distilled_adapters(adapters):
    with ExitStack() as stack:
        for layer, hook in adapters:
            stack.enter_context(layer.register_forward_hook(hook))
        yield



class ResidentTwoStages:
    @torch.inference_mode()
    def __init__(self, args):
        self.denoise_device = torch.device("cuda:0")
        self.decode_device = torch.device("cuda:1")
        self.dtype = torch.bfloat16
        paths = args.model_paths
        start = time.monotonic()
        device = self.denoise_device
        with torch.cuda.device(device):
            self.stage = ResidentDiffusionStage.from_checkpoint(
                paths.transformer(), self.dtype, device, loras=tuple(args.lora or ()),
            ).load()
            self.prompt_encoder = prompt_encoder(paths, self.dtype, device, offload_mode="cpu")
            self.duration = DurationPredictor.from_checkpoint(paths.duration_head_path, self.dtype, device)
            self.conditioner = ImageConditioner(paths.video_vae(), self.dtype, device)
            self.encoder = self.conditioner.preload().encoder
            self.adapters = _load_distilled_adapters(
                self.stage.transformer, args.distilled_lora or (), device, self.dtype,
            )
            self.upsampler = UpscaleVideo(
                paths.video_vae(), args.spatial_upsampler_path, self.dtype, device
            ).preload()
        self.decoder = ResidentDecoder(args, self.decode_device, self.dtype)
        logger.info("resident models ready denoise=%s decode=%s elapsed=%.3fs",
                    device, self.decode_device, time.monotonic() - start)

    def _conditionings(self, images, height, width):
        return image_conditionings(
            images=images, video_encoder=self.encoder, device=self.denoise_device,
            dtype=self.dtype, height=height, width=width,
        )

    @torch.inference_mode()
    def run(self, args, work_dir):
        emit = _write_stage(work_dir)
        height, width, fps = args.height, args.width, args.frame_rate
        assert_resolution(height=height, width=width, is_two_stage=True)
        require_num_frames_source(args.num_frames, self.duration)
        images = self.conditioner.resolve_crf(args.images)
        hdr = resolve_hdr_color_space(images=images, hdr=args.hdr)
        condition_images = self.conditioner.load_conditionings(images, color_space=hdr)

        emit("stage_1")
        device = self.denoise_device
        with torch.cuda.device(device):
            generator = torch.Generator(device=device).manual_seed(args.seed)
            positive, negative = self.prompt_encoder(
                [args.prompt, args.negative_prompt], enhance_first_prompt=args.enhance_prompt,
                enhance_prompt_image=images[0].path if images else None,
                enhance_static_cache=args.enhance_static_cache,
            )
            video_context, audio_context = positive.video_encoding, positive.audio_encoding
            frames = resolve_num_frames(
                args.num_frames, self.duration, video_encoding=video_context,
                audio_encoding=audio_context, frame_rate=fps,
            )
            height_1, width_1 = height // 2, width // 2
            denoiser = GuidedDenoiser(
                video_guider=_guider(args, "video", args.a2v_guidance_scale, negative.video_encoding),
                audio_guider=_guider(args, "audio", args.v2a_guidance_scale, negative.audio_encoding),
            )
            sigmas = flow_sigmas(args.num_inference_steps).to(device)
            video, audio = _run_denoise(
                self.stage, denoiser=denoiser, sigmas=sigmas, noiser=GaussianNoiser(generator=generator),
                width=width_1, height=height_1, frames=frames, fps=fps, device=device, dtype=self.dtype,
                video_context=video_context, audio_context=audio_context, noise_scale=1.0,
                conditionings=self._conditionings(condition_images, height_1, width_1),
                max_batch_size=args.max_batch_size,
            )

        rng_state = generator.get_state()
        emit("stage_2")
        with torch.cuda.device(device):
            generator = torch.Generator(device=device).set_state(rng_state)
            noiser = GaussianNoiser(generator=generator)
            upscaled = self.upsampler(video.latent[:1])
            sigmas = STAGE_2_DISTILLED_SIGMAS.to(device, torch.float32)
            with _apply_distilled_adapters(self.adapters):
                video, _ = _run_denoise(
                    self.stage, denoiser=SimpleDenoiser(),
                    sigmas=sigmas, noiser=noiser,
                    width=width, height=height, frames=frames, fps=fps, device=device, dtype=self.dtype,
                    video_context=video_context, audio_context=audio_context,
                    video_latent=upscaled, audio_latent=audio.latent, noise_scale=sigmas[0].item(),
                    freeze_audio=True,
                    conditionings=self._conditionings(condition_images, height, width),
                )

        emit("decode")
        logger.info("Decoding video on %s", self.decode_device)
        self.decoder.decode(
            video.latent, audio.latent, generator, frames, height, width, fps, hdr, args.output_path,
        )


class ResidentDecoder:
    def __init__(self, args, device, dtype):
        self.decode_device = device
        self.dtype = dtype
        paths = args.model_paths
        with torch.cuda.device(self.decode_device):
            self.video_decoder = VideoDecoder(
                paths.video_vae(), self.dtype, self.decode_device,
                diffvae_optimization=args.diffvae_optimization,
            )
            self.video_vae_dtype = vae_dtype_for_hdr(resolve_hdr_color_space(images=args.images, hdr=args.hdr), self.dtype)
            self.video_vae = self.video_decoder.load(self.video_vae_dtype)
            self.audio_decoder = AudioDecoder(paths.audio_vae(), self.dtype, self.decode_device).preload()

    @torch.inference_mode()
    def decode(self, video, audio, generator, frames, height, width, fps, hdr, output_path):
        vae_dtype = vae_dtype_for_hdr(hdr, self.dtype)
        with torch.cuda.device(self.decode_device):
            decoded_latent = video.to(self.decode_device, dtype=vae_dtype)
            audio_latent = audio.to(self.decode_device)
            if generator.device != self.decode_device:
                generator = torch.Generator(device=self.decode_device).set_state(generator.get_state())
            if vae_dtype != self.video_vae_dtype:
                self.video_vae = None
                self.video_vae = self.video_decoder.load(vae_dtype)
                self.video_vae_dtype = vae_dtype
            torch.cuda.empty_cache()
            tiling = ensure_tiling_config(
                AUTO_TILING,
                vae_checkpoint_path=self.video_decoder.checkpoint_path,
                video_shape=VideoPixelShape(batch=1, frames=frames, height=height, width=width, fps=fps),
                diffvae_optimization=self.video_decoder.diffvae_optimization, device=self.decode_device,
                vae_dtype=vae_dtype,
            )
            encode_video(
                video=self.video_vae.decode_video(decoded_latent, tiling, generator),
                fps=fps, audio=self.audio_decoder(audio_latent),
                output_path=output_path, video_chunks_number=get_video_chunks_number(frames, tiling),
                color_space=hdr,
            )


def _guider(args, modality, guidance_scale, negative_context):
    return MultiModalGuider(
        params=guider_params(args, modality, guidance_scale), negative_context=negative_context,
    )


def guider_params(args, modality, guidance_scale):
    return MultiModalGuiderParams(
        cfg_scale=getattr(args, f"{modality}_cfg_guidance_scale"),
        stg_scale=getattr(args, f"{modality}_stg_guidance_scale"),
        rescale_scale=getattr(args, f"{modality}_rescale_scale"),
        modality_scale=guidance_scale,
        skip_step=getattr(args, f"{modality}_skip_step"),
        stg_blocks=getattr(args, f"{modality}_stg_blocks"),
    )
