"""Coarse synthesis and reference-guided detailing on the DFR canvas."""

from typing import NamedTuple

from phanmovie_executor.pipelines.images import image_conditionings

from phanmovie_executor.pipelines.conditioning import (
    VideoConditionByReferenceLatent,
    VideoGeneratedKeyframeSlots,
)
from phanmovie_executor.pipelines.geometry import (
    ModalitySpec,
    VideoAudio,
    create_initial_audio_latent,
    create_initial_video_latent,
)
from phanmovie_executor.pipelines.guidance import SimpleDenoiser


class PassResult(NamedTuple):
    video_state: object
    audio_state: object
    keyframes: dict


def _sample(
    *,
    stage,
    video,
    audio,
    shape,
    positions,
    slot_initial,
    low_resolution,
    noiser,
    sigmas,
    loop,
    images,
    image_conditioner,
    device,
    dtype,
    video_context,
):
    bindings = []
    if images:
        bindings = image_conditioner(
            lambda encoder: image_conditionings(
                images=images,
                video_encoder=encoder,
                height=shape.height,
                width=shape.width,
                device=device,
                dtype=dtype,
            )
        )
    bindings.append(
        VideoGeneratedKeyframeSlots(
            pixel_frame_indices=list(positions), initial_keyframes=slot_initial
        )
    )
    scale = 1.0
    if low_resolution is not None:
        reference, downscale = low_resolution
        bindings.append(
            VideoConditionByReferenceLatent(
                latent=reference, downscale_factor=downscale, strength=1.0
            )
        )
        scale = sigmas[0].item()
    spec = ModalitySpec(
        video, 60.0 if shape.fps > 30.0 else shape.fps, video_context, bindings, scale
    )
    v, a = stage(
        denoiser=SimpleDenoiser(),
        sigmas=sigmas.float(),
        noiser=noiser,
        modalities=VideoAudio(spec, audio),
        loop=loop,
    )
    if v is None or a is None or v.generated_keyframes is None:
        raise RuntimeError(
            "DFR denoising must produce video, audio and standalone keyframes"
        )
    encoded = v.generated_keyframes.split(1, dim=2)
    return PassResult(v, a, dict(zip(positions, encoded, strict=True)))


def denoise_stage1(
    *, stage, video_shape, positions, audio_context, device, dtype, loop=None, **options
):
    scale = stage.video_scale_factors
    latent = create_initial_video_latent(
        pixel_shape=video_shape, device=device, dtype=dtype, scale_factors=scale
    )
    sound = create_initial_audio_latent(
        latent, fps=video_shape.fps, video_scale_factors=scale
    )
    return _sample(
        stage=stage,
        video=latent,
        audio=ModalitySpec(sound, video_shape.fps, audio_context),
        shape=video_shape,
        positions=positions,
        slot_initial=None,
        low_resolution=None,
        device=device,
        dtype=dtype,
        loop=loop,
        **options,
    )


def denoise_stage2(
    *,
    stage,
    video_shape,
    keyframes,
    half_res_reference,
    downscale_factor,
    upsampler,
    audio_latent,
    audio_context,
    sigmas,
    loop=None,
    **options,
):
    import torch

    video = upsampler(half_res_reference)
    slots = upsampler(torch.cat(list(keyframes.values()), dim=2))
    audio = ModalitySpec(
        audio_latent, video_shape.fps, audio_context, noise_scale=sigmas[0].item()
    )
    return _sample(
        stage=stage,
        video=video,
        audio=audio,
        shape=video_shape,
        positions=list(keyframes),
        slot_initial=slots,
        low_resolution=(half_res_reference, downscale_factor),
        loop=loop,
        sigmas=sigmas,
        **options,
    )
