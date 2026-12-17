"""Load and sample the joint video/audio flow model from a split checkpoint."""

import json
from contextlib import contextmanager
from copy import copy
from dataclasses import replace

import torch
from safetensors import safe_open

from phanmovie_executor.models.sampling import euler_denoise
from phanmovie_executor.models.transformer import FlowPrediction
from phanmovie_executor.pipelines.geometry import VideoAudio
from phanmovie_executor.pipelines.resident_loras import ResidentLoRAs

from .geometry import VIDEO_SCALE
from .latents import (
    AudioLatentShape,
    AudioPatchifier,
    DenoiseMask,
    LatentTools,
    VideoLatentShape,
    VideoPatchifier,
)


class ForwardBatches(torch.nn.Module):
    """Bound transformer activation memory while evaluating classifier-free guidance."""

    def __init__(self, model, limit):
        super().__init__()
        if limit < 1:
            raise ValueError("max_batch_size must be positive")
        self.model = model
        self.limit = limit

    @property
    def num_blocks(self):
        return self.model.num_blocks

    def forward(self, video, audio, perturbations):
        size = (video if video is not None else audio).latent.size(0)
        if size <= self.limit:
            return self.model(video=video, audio=audio, perturbations=perturbations)
        sizes = [min(self.limit, size - start) for start in range(0, size, self.limit)]
        videos = video.split(sizes) if video is not None else [None] * len(sizes)
        sounds = audio.split(sizes) if audio is not None else [None] * len(sizes)
        results = []
        start = 0
        for v, a, count in zip(videos, sounds, sizes, strict=True):
            perturb = (
                perturbations.batch_slice(start, start + count)
                if perturbations is not None
                else None
            )
            results.append(self.model(video=v, audio=a, perturbations=perturb))
            start += count
        return tuple(
            torch.cat(items) if items[0] is not None else None
            for items in zip(*results, strict=True)
        )


class DiffusionStage:
    def __init__(
        self,
        path,
        config,
        dtype,
        device,
        *,
        loras=(),
        active_weights=None,
        scale_factors=VIDEO_SCALE,
        offload="none",
    ):
        self.path = str(path)
        self.config = config
        self.dtype = dtype
        self.device = device
        self.loras = tuple(loras)
        self.video_scale_factors = scale_factors
        self._shared = active_weights
        self.offload = offload
        self._model_wrapper = None
        self.quantization = None

    @classmethod
    def from_checkpoint(cls, checkpoint_path, dtype, device, **options):
        with safe_open(
            str(checkpoint_path), framework="pt", device="cpu"
        ) as checkpoint:
            config = json.loads(checkpoint.metadata()["config"])["transformer"]
        offload = options.get("offload_mode", "none")
        offload = getattr(offload, "value", offload)
        if offload not in ("none", "cpu", "disk"):
            raise ValueError(f"Unknown transformer offload mode {offload!r}")
        if (
            not config.get("use_keyframes_abs_pos_embedding")
            or not config.get("cross_attention_adaln")
            or options.get("compilation_config")
            or options.get("quantization")
        ):
            raise ValueError(
                "Use the split LTX 2.5 BF16 transformer for single-device inference"
            )
        return cls(
            checkpoint_path,
            config,
            dtype,
            device,
            loras=options.get("loras", ()),
            scale_factors=options.get("scale_factors", VIDEO_SCALE),
            active_weights=options.get("active_weights"),
            offload=offload,
        )

    @property
    def supports_generated_keyframes(self):
        return bool(self.config.get("use_keyframes_abs_pos_embedding"))

    def with_loras(self, adapters):
        other = copy(self)
        other.loras = tuple(adapters)
        return other

    def with_model_wrapper(self, wrapper):
        other = copy(self)
        other._model_wrapper = wrapper
        return other

    def _load(self, device):
        with safe_open(self.path, framework="pt", device="cpu") as weights:
            return FlowPrediction.load(weights, self.config, device, self.offload)

    def _build_transformer(self, device=None):
        model = self._load(device or self.device)
        if self.loras:
            # This model belongs to a single stage. Materialize each fused linear
            # once so denoising does not repeat adapter GEMMs at every timestep.
            adapters = ResidentLoRAs(model)
            adapters.fuse([(lora.path, lora.strength) for lora in self.loras])
        return model

    @contextmanager
    def _transformer_ctx(self, **kwargs):
        if self._shared is None and self.offload == "none":
            yield self._build_transformer()
            return
        cache = self._shared if self._shared is not None else {}
        if "flow_model" not in cache:
            model = self._load(self.device)
            cache.update(flow_model=model, adapters=ResidentLoRAs(model))
        adapters = cache["adapters"]
        factors = adapters.prepare([(item.path, item.strength) for item in self.loras])
        with adapters.activate(factors):
            yield cache["flow_model"]

    def release_transformer(self):
        if self._shared is not None:
            self._shared.clear()

    def _prepare(self, spec, tools, noiser):
        if spec is None:
            return None
        state = tools.create_initial_state(self.device, self.dtype, spec.latent)
        for condition in spec.conditionings or ():
            state = condition.apply_to(latent_state=state, latent_tools=tools)
        state = replace(state, denoise_mask=state.denoise_mask.compact(self.device))
        state = noiser(state, spec.noise_scale)
        if spec.frozen:
            frozen_mask = DenoiseMask(
                torch.zeros_like(state.denoise_mask.tensor, device="cpu")
            ).compact(self.device)
            state = replace(state, denoise_mask=frozen_mask, frozen=True)
        return state

    def __call__(
        self, denoiser, sigmas, noiser, modalities, loop=None, max_batch_size=1
    ):
        video, audio = modalities
        if video is None and audio is None:
            raise ValueError("Denoising requires a video or audio latent")
        vt = (
            LatentTools(
                VideoLatentShape(*video.latent.shape),
                VideoPatchifier(),
                fps=video.conditioning_fps,
                scale_factors=self.video_scale_factors,
            )
            if video is not None
            else None
        )
        at = (
            LatentTools(AudioLatentShape(*audio.latent.shape), AudioPatchifier())
            if audio is not None
            else None
        )
        with self._transformer_ctx(video_tools=vt) as model:
            model = self._model_wrapper(model, vt) if self._model_wrapper else model
            states = (loop or euler_denoise)(
                sigmas=sigmas,
                video_state=self._prepare(video, vt, noiser),
                audio_state=self._prepare(audio, at, noiser),
                transformer=ForwardBatches(model, max_batch_size),
                denoiser=denoiser,
                v_context=video.context if video is not None else None,
                a_context=audio.context if audio is not None else None,
            )
        return VideoAudio(
            *(
                tools.unpatchify(tools.clear_conditioning(state))
                if state is not None
                else None
                for state, tools in zip(states, (vt, at), strict=True)
            )
        )
