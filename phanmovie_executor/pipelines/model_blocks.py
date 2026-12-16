"""Load the shared text, upsampling and codec blocks for a single-device workflow."""

import torch

from phanmovie_executor.models.audio import AudioDecoder
from phanmovie_executor.models.duration import DurationPredictor
from phanmovie_executor.models.upsampling import UpscaleVideo
from phanmovie_executor.pipelines.images import ImageConditioner
from phanmovie_executor.pipelines.prompts import prompt_encoder
from phanmovie_executor.pipelines.video import VideoDecoder


class ModelBlocks:
    def __init__(
        self,
        model_paths,
        spatial_upsampler_path,
        *,
        device=None,
        registry=None,
        alloc_trim_strategy="trim",
        offload_mode="none",
        diffvae_optimization="chunked_eager",
        prompt_enhancer_gemma_root=None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = torch.bfloat16
        self.registry = registry
        location = (self.dtype, self.device)
        options = dict(registry=self.registry, alloc_trim_strategy=alloc_trim_strategy)
        self.image_conditioner = ImageConditioner(model_paths.video_vae(), *location)
        self.prompt_encoder = prompt_encoder(
            model_paths,
            *location,
            offload_mode=offload_mode,
            prompt_enhancer_gemma_root=prompt_enhancer_gemma_root,
            **options,
        )
        self.upsampler = UpscaleVideo(
            model_paths.video_vae(), spatial_upsampler_path, *location
        )
        self.duration_predictor = DurationPredictor.from_checkpoint(
            model_paths.duration_head_path, *location
        )
        self.video_decoder = VideoDecoder(
            model_paths.video_vae(),
            *location,
            diffvae_optimization=diffvae_optimization,
            **options,
        )
        self.audio_decoder = AudioDecoder(model_paths.audio_vae(), *location)
