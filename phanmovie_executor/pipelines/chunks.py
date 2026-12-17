"""Stream consecutive denoising windows, retaining each stage's overlap independently."""

from dataclasses import dataclass, replace

import torch

from .conditioning import (
    DecodeKeyframes,
    LatentReplacement,
    StillGuide,
    VideoGeneratedKeyframeSlots,
)
from .geometry import (
    ModalitySpec,
    VideoAudio,
    create_initial_audio_latent,
    create_initial_video_latent,
)
from .guidance import SimpleDenoiser
from .images import image_conditionings
from .media_output import PlaybackSegment


@dataclass(frozen=True)
class ChunkConfig:
    chunk_pixel_frames: int = 97
    next_video_carry_frames: int = 25
    overlap_blend_frames: int | None = None


@dataclass(frozen=True)
class Chunk:
    start: int
    frames: int
    prefix: int
    carry: int
    blend: int
    video: torch.Tensor
    audio: torch.Tensor
    context: VideoAudio
    guide_video: object
    guide_audio: object = None
    slots: tuple = ()
    planes: object = None
    preceding: tuple = ()


def chunk_config_from_args(args):
    settings = {
        k: getattr(args, k, None)
        for k in ("chunk_pixel_frames", "chunk_carry_frames", "chunk_blend_frames")
    }
    if not getattr(args, "chunked", False) and all(
        v is None for v in settings.values()
    ):
        return None
    return ChunkConfig(
        settings["chunk_pixel_frames"] or 97,
        25
        if settings["chunk_carry_frames"] is None
        else settings["chunk_carry_frames"],
        settings["chunk_blend_frames"],
    )


def generate_uniform_chunks(
    *,
    target,
    context,
    device,
    dtype,
    config,
    video_scale_factors,
    generated_keyframes=0,
    make_video_conditionings=None,
):
    length, carry = config.chunk_pixel_frames, config.next_video_carry_frames
    if length < 1 or (length - 1) % 8 or carry < 0 or (carry and (carry - 1) % 8):
        raise ValueError("Window length and carry must be on the 8k+1 frame grid")
    if target.frames > length and not 17 <= carry < length:
        raise ValueError(
            "Windowed generation requires at least 17 frames of overlap and a longer window"
        )
    blend = (
        carry if config.overlap_blend_frames is None else config.overlap_blend_frames
    )
    if not 0 <= blend <= carry:
        raise ValueError("Window blend exceeds the overlap")
    start = 0
    while start < target.frames:
        frames = min(target.frames - start, length)
        prefix = carry if start else 0
        outgoing = carry if start + frames < target.frames else 0
        if isinstance(generated_keyframes, int):
            n = generated_keyframes
            if n < 0 or (n and n > frames - prefix - 2):
                raise ValueError("Generated keyframe count exceeds the window")
            n_inner = n - int(bool(n and outgoing))
            positions = (
                torch.linspace(prefix, frames - 1, n_inner + 2)
                .round()
                .long()
                .tolist()[1:-1]
                if n_inner
                else []
            )
            if n and outgoing:
                positions.append(frames - 1)
        else:
            positions = [
                frame - start
                for frame in generated_keyframes
                if start + prefix <= frame < start + frames
            ]
        video = create_initial_video_latent(
            pixel_shape=target._replace(frames=frames),
            device=device,
            dtype=dtype,
            scale_factors=video_scale_factors,
        )
        audio = create_initial_audio_latent(
            video, fps=target.fps, video_scale_factors=video_scale_factors
        )
        yield Chunk(
            start,
            frames,
            prefix,
            outgoing,
            blend if outgoing else 0,
            video,
            audio,
            context,
            make_video_conditionings,
            slots=tuple(positions),
        )
        start += frames - outgoing


def assert_image_frames_in_clip(images, frames):
    for image in images:
        image.assert_in_clip(frames)


def images_for_chunk(chunk, images):
    return [
        img.map_frame_index(lambda frame: frame - chunk.start)
        for img in images
        if chunk.start + chunk.prefix <= img.frame_idx < chunk.start + chunk.frames
    ]


def image_conditionings_for_chunk(chunk, *, images, video_encoder):
    lat = chunk.video
    return image_conditionings(
        images=images_for_chunk(chunk, images),
        height=lat.size(-2) * 32,
        width=lat.size(-1) * 32,
        device=lat.device,
        dtype=lat.dtype,
        video_encoder=video_encoder,
    )


def replace_audio_conditionings(chunks, fn):
    return (replace(c, guide_audio=fn) for c in chunks)


def replace_video_conditionings(chunks, fn):
    return (replace(c, guide_video=fn) for c in chunks)


def spatially_upsample_chunks(chunks, upsampler):
    for chunk in chunks:
        yield replace(
            chunk,
            video=upsampler(chunk.video),
            planes=upsampler(chunk.planes) if chunk.planes is not None else None,
            preceding=tuple((i, upsampler(plane)) for i, plane in chunk.preceding),
        )


def denoise_chunks(
    chunks,
    stage,
    *,
    sigmas,
    noiser,
    fps,
    denoiser=None,
    max_batch_size=1,
    freeze_audio=False,
):
    scale = sigmas[0].item()
    predict = denoiser or SimpleDenoiser()
    carry_video = carry_audio = None
    prior = ()
    for c in chunks:
        guides = list(c.guide_video(c)) if c.guide_video else []
        sound = list(c.guide_audio(c)) if c.guide_audio else []
        if c.slots:
            guides.append(VideoGeneratedKeyframeSlots(c.slots, c.planes))
        incoming = prior or c.preceding
        guides.extend(StillGuide(plane, frame, 1.0) for frame, plane in incoming)
        if carry_video is not None:
            guides.append(LatentReplacement(carry_video, 0, 1.0))
            sound.append(LatentReplacement(carry_audio, 0, 1.0))
        video = ModalitySpec(c.video, fps, c.context.video, guides, scale)
        audio = ModalitySpec(
            c.audio,
            fps,
            c.context.audio,
            sound,
            0.0 if freeze_audio else scale,
            freeze_audio,
        )
        v, a = stage(
            denoiser=predict,
            sigmas=sigmas,
            noiser=noiser,
            modalities=VideoAudio(video, audio),
            loop=None,
            max_batch_size=max_batch_size,
        )
        output = replace(
            c,
            video=v.latent,
            audio=c.audio if freeze_audio else a.latent,
            planes=v.generated_keyframes,
            preceding=incoming,
        )
        if c.carry:
            carry_video = output.video[:, :, -(1 + (c.carry - 1) // 8) :].clone()
            carry_audio = output.audio[
                :, :, -max(1, round(c.carry / fps * 25)) :
            ].clone()
            prior = tuple(
                (p - c.frames + c.carry, output.planes[:, :, i : i + 1])
                for i, p in enumerate(c.slots)
                if p >= c.frames - c.carry
            )
        yield output


def decode_chunks(
    chunks,
    video_decoder,
    audio_decoder,
    *,
    fps,
    tiling_config=None,
    dtype=None,
    generator=None,
    keyframes=False,
):
    pending = None
    for c in chunks:
        planes = list(c.preceding) + [
            (pos, c.planes[:, :, i : i + 1])
            for i, pos in enumerate(c.slots)
            if c.planes is not None
        ]
        keys = None
        if keyframes and planes:
            keys = DecodeKeyframes(
                torch.cat([z for _, z in planes], dim=2),
                torch.tensor([frame for frame, _ in planes]),
            )
        batches = video_decoder(
            c.video, tiling_config, generator, dtype=dtype, keyframes=keys
        )
        sound = audio_decoder(c.audio) if audio_decoder is not None else None
        if not c.prefix and not c.carry:
            if sound is not None:
                sound = replace(
                    sound,
                    waveform=sound.waveform[
                        ...,
                        -min(
                            sound.waveform.shape[-1],
                            round(c.frames / fps * sound.sampling_rate),
                        ) :,
                    ],
                )
            for i, batch in enumerate(batches):
                yield PlaybackSegment(batch, sound if i == 0 else None)
            continue
        video = torch.cat(list(batches))
        blend = len(pending.video) if pending is not None else 0
        video = video[max(0, c.prefix - blend) :]
        if blend:
            alpha = torch.linspace(
                0, 1, blend, device=video.device, dtype=video.dtype
            ).reshape(-1, 1, 1, 1)
            video[:blend] = torch.lerp(pending.video.to(video), video[:blend], alpha)
        if sound is not None:
            rate = sound.sampling_rate
            waveform = sound.waveform[
                ..., -min(sound.waveform.shape[-1], round(len(video) / fps * rate)) :
            ]
            if blend and pending.audio is not None:
                common = min(waveform.size(-1), pending.audio.waveform.size(-1))
                angle = torch.linspace(0, torch.pi / 2, common, device=waveform.device)
                waveform[..., :common] = (
                    pending.audio.waveform[..., -common:] * angle.cos()
                    + waveform[..., :common] * angle.sin()
                )
            sound = replace(sound, waveform=waveform)
        cut = len(video) - c.blend
        sample_cut = round(cut / fps * sound.sampling_rate) if sound is not None else 0
        yield PlaybackSegment(
            video[:cut],
            replace(sound, waveform=sound.waveform[..., :sample_cut])
            if sound is not None
            else None,
        )
        pending = (
            PlaybackSegment(
                video[cut:],
                replace(sound, waveform=sound.waveform[..., sample_cut:])
                if sound is not None
                else None,
            )
            if c.blend
            else None
        )
