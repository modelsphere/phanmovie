"""Temporal refinement and reference-guided final enlargement for distilled generation."""

import math
from dataclasses import replace
from itertools import pairwise, product
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch

from phanmovie_executor.models.sampling import GaussianNoiser, ancestral_sampler_kwargs
from ..conditioning import (
    LatentReplacement,
    StillGuide,
    VideoConditionByReferenceLatent,
    VideoGeneratedKeyframeSlots,
)
from ..geometry import ModalitySpec, VideoAudio
from ..guidance import SimpleDenoiser
from ..images import image_conditionings


class Result(NamedTuple):
    video_state: object
    keyframes: dict


def _windows(seams, rounds, frames, step):
    seams = seams or [frames - 1]
    boundaries = [0, *seams]
    if boundaries[-1] != frames - 1 or any(
        b <= a or b % step for a, b in pairwise(boundaries)
    ):
        raise ValueError("DFR seams must partition the full causal canvas")
    count = min(len(seams), 2**rounds)
    base, extra = divmod(len(seams), count)
    cursor = 0
    for i in range(count):
        stop = cursor + base + int(i < extra)
        yield boundaries[cursor], boundaries[stop]
        cursor = stop


def _window_input(latent, planes, previous, seam, end, step):
    if previous is None:
        return latent[:, :, : end // step + 1], 0, 0, None
    origin = max(p for p in planes if p < seam)
    first = origin // step
    locked = 1 + (seam - origin) // step
    old_origin, old = previous
    start = first + 1 - old_origin
    pin = torch.cat((planes[origin], old[:, :, start : start + locked - 1]), dim=2)
    window = torch.cat(
        (planes[origin], latent[:, :, first + 1 : end // step + 1]), dim=2
    )
    return window, origin, locked, LatentReplacement(pin, 0, 1.0)


def _stills(images, conditioner, shape, scale, start, end, resume, dtype, device):
    mapped = [
        img.map_frame_index(lambda p: p * scale - start)
        for img in images
        if max(start, resume) <= img.frame_idx * scale <= end
    ]
    if not mapped:
        return []
    return conditioner(
        lambda encoder: image_conditionings(
            images=mapped,
            height=shape.height,
            width=shape.width,
            video_encoder=encoder,
            dtype=dtype,
            device=device,
        )
    )


def _audio_for_window(latent, shape, start, length, duration):
    fps = 60.0 if shape.fps > 30.0 else shape.fps
    source = latent.size(2)
    first = start / shape.fps / duration * source
    last = (start + length) / shape.fps / duration * source
    count = round(length / fps * 25)
    phase = (
        first
        + (last - first)
        / count
        * torch.arange(count, device=latent.device, dtype=torch.float32)
    ).clamp(0, source - 1)
    low = phase.long()
    weight = (phase - low.float()).to(latent.dtype).view(1, 1, -1, 1)
    return (
        latent[:, :, low] * (1 - weight)
        + latent[:, :, (low + 1).clamp_max(source - 1)] * weight
    )


def _sample_window(
    stage,
    initial,
    guides,
    audio_latent,
    shape,
    origin,
    duration,
    step,
    video_context,
    audio_context,
    noise_scale,
    noiser,
    sigmas,
    loop,
):
    fps = 60.0 if shape.fps > 30.0 else shape.fps
    audio = _audio_for_window(
        audio_latent, shape, origin, 1 + (initial.size(2) - 1) * step, duration
    )
    video = ModalitySpec(initial, fps, video_context, guides, noise_scale)
    sound = ModalitySpec(audio, fps, audio_context, noise_scale=0.0, frozen=True)
    state, _ = stage(
        denoiser=SimpleDenoiser(),
        sigmas=sigmas.float(),
        noiser=noiser,
        modalities=VideoAudio(video, sound),
        loop=loop,
    )
    return state


def run_one_temporal_round(
    *,
    round_idx,
    stage,
    temporal_upsampler,
    video_state,
    keyframes,
    video_shape,
    noiser,
    sigmas,
    audio_latent,
    source_duration,
    seed,
    temporal_scale,
    image_conditioner,
    images,
    video_context,
    audio_context,
    dtype,
    device,
):
    latent = temporal_upsampler(video_state.latent[:1])
    planes = {2 * t: value for t, value in keyframes.items()}
    seams = sorted(planes)
    midpoints = [(a + b) // 2 for a, b in pairwise([0, *seams])]
    output = []
    previous = None
    for i, (seam, end) in enumerate(
        _windows(seams, round_idx, video_shape.frames, temporal_scale)
    ):
        chunk, origin, lock, pin = _window_input(
            latent, planes, previous, seam, end, temporal_scale
        )
        resume = seam + 1 if i else 0
        guides = _stills(
            images,
            image_conditioner,
            video_shape,
            2**round_idx,
            origin,
            end,
            0,
            dtype,
            device,
        )
        guides.extend(
            StillGuide(planes[t], t - origin, 0.95) for t in seams if resume <= t <= end
        )
        slots = [
            t for t in midpoints if (seam + temporal_scale if i else 0) <= t <= end
        ]
        if slots:
            local = [t - origin for t in slots]
            cells = [
                min(chunk.size(2) - 1, max(0, round(t / temporal_scale))) for t in local
            ]
            guides.append(VideoGeneratedKeyframeSlots(local, chunk[:, :, cells]))
        if pin:
            guides.append(pin)
        state = _sample_window(
            stage,
            chunk,
            guides,
            audio_latent,
            video_shape,
            origin,
            source_duration,
            temporal_scale,
            video_context,
            audio_context,
            sigmas[0].item(),
            noiser,
            sigmas,
            ancestral_sampler_kwargs(seed, dtype, 1000 * round_idx + i, eta=0.5)[
                "loop"
            ],
        )
        previous = (origin // temporal_scale, state.latent)
        output.append(state.latent[:, :, lock:])
        if slots:
            for t, plane in zip(
                slots, state.generated_keyframes.split(1, dim=2), strict=True
            ):
                planes.setdefault(t, plane)
    return (
        replace(video_state, latent=torch.cat(output, dim=2), generated_keyframes=None),
        dict(sorted(planes.items())),
        seams,
    )


def _regions(n):
    count = max(1, math.ceil((n - 2) / 30))
    base, extra = divmod(n + 2 * (count - 1), count)
    start = 0
    for i in range(count):
        end = start + base + int(i < extra)
        ramp = torch.ones(end - start)
        if start:
            ramp[:2] = torch.tensor([1 / 3, 2 / 3])
        if end < n:
            ramp[-2:] = torch.tensor([2 / 3, 1 / 3])
        yield slice(start, end), ramp
        start = end - 2


class SpatialTiles(torch.nn.Module):
    def __init__(self, model, tools):
        super().__init__()
        self.model = model
        self.shape = tools.target_shape

    @property
    def num_blocks(self):
        return self.model.num_blocks

    def forward(self, video, audio, perturbations):
        _, _, t, h, w = self.shape
        n = t * h * w
        grid = torch.arange(n, device=video.latent.device).reshape(t, h, w)
        extras = video.positions[:, :, n:]
        tiles = []
        uses = torch.zeros(extras.size(2), device=grid.device)
        for (ys, yw), (xs, xw) in product(_regions(h), _regions(w)):
            indices = grid[:, ys, xs].reshape(-1)
            positions = video.positions[:, :, indices]
            lo = positions[..., 0].amin(2, keepdim=True)
            hi = positions[..., 1].amax(2, keepdim=True)
            present = (
                ((extras[..., 0] < hi) & (extras[..., 1] > lo)).all(1)
                | (extras[:, 0, :, 0] < 0)
            ).any(0)
            uses += present
            tiles.append(
                (indices, present, lo, (yw[:, None] * xw).expand(t, -1, -1).reshape(-1))
            )
        result = None
        sound = None
        for indices, present, lo, ramp in tiles:
            extra = present.nonzero().flatten()
            selection = torch.cat((indices, extra + n))
            times = replace(
                video.timesteps, indices=video.timesteps.indices[:, selection]
            )
            tile = replace(
                video,
                latent=video.latent[:, selection],
                positions=video.positions[:, :, selection] - lo.unsqueeze(-1),
                timesteps=times,
                attention_mask=video.attention_mask[:, selection][:, :, selection]
                if video.attention_mask is not None
                else None,
                keyframes_mask=video.keyframes_mask[:, selection]
                if video.keyframes_mask is not None
                else None,
            )
            pred, apred = self.model(
                video=tile, audio=audio, perturbations=perturbations
            )
            if result is None:
                result = pred.new_zeros(video.latent.shape)
            weights = torch.cat((ramp.to(pred), uses[extra].reciprocal().to(pred)))
            result[:, selection] += pred * weights[None, :, None]
            if apred is not None:
                sound = apred if sound is None else sound + apred
        return result, sound / len(tiles) if sound is not None else None


def _enlarge_planes(planes, video_decoder, image_conditioner, device, dtype, seed):
    labels = list(planes)
    generators = [
        torch.Generator(device=device).manual_seed(seed + 4000 + i)
        for i in range(len(labels))
    ]
    decoded = video_decoder.decode_owned_single_frames(
        list(planes.values()), generators
    )
    images = {}
    for i, batch in zip(decoded.indices, decoded.planes, strict=True):
        rgb = (batch[0].float().clamp(0, 1) * 255).round().byte().cpu().numpy()
        image = Image.fromarray(rgb)
        up = image.resize((2 * image.width, 2 * image.height), Image.Resampling.LANCZOS)
        # Normalize on the host before BF16 conversion. CUDA scalar division can
        # round a midpoint differently and perturb the re-encoded keyframe.
        array = torch.from_numpy(np.asarray(up, dtype=np.float32) / np.float32(255)).to(
            device
        )
        images[i] = (
            (array * 2 - 1).permute(2, 0, 1)[None, :, None].contiguous().to(dtype)
        )
    encoded = decoded.gather(
        image_conditioner(
            lambda encoder: {i: encoder(image) for i, image in images.items()}
        )
    )
    return {t: encoded[i].to(device) for i, t in enumerate(labels)}


def run_spatial_epilogue(
    *,
    stage,
    upsampler,
    video_decoder,
    video_state,
    keyframes,
    video_shape,
    temporal_upscalings,
    last_window_seams,
    sigmas,
    downscale_factor,
    audio_latent,
    source_duration,
    seed,
    temporal_scale,
    image_conditioner,
    images,
    video_context,
    audio_context,
    dtype,
    device,
    loop=None,
):
    guide = video_state.latent[:1]
    decoded = dict(keyframes)
    if not any(i.frame_idx == 0 for i in images):
        decoded[-1] = guide[:, :, :1]
    planes = _enlarge_planes(
        decoded, video_decoder, image_conditioner, device, dtype, seed
    )
    opening = planes.pop(-1, None)
    latent = upsampler(guide)
    windows = _windows(
        last_window_seams,
        temporal_upscalings,
        video_shape.frames,
        temporal_scale,
    )
    previous = None
    output = []
    tiled = stage.with_model_wrapper(SpatialTiles)
    for i, (seam, end) in enumerate(windows):
        chunk, origin, lock, pin = _window_input(
            latent, planes, previous, seam, end, temporal_scale
        )
        resume = seam + 1 if i else 0
        guides = _stills(
            images,
            image_conditioner,
            video_shape,
            2**temporal_upscalings,
            origin,
            end,
            resume,
            dtype,
            device,
        )
        guides.extend(
            StillGuide(z, t - origin, 1.0)
            for t, z in planes.items()
            if max(origin, resume) <= t <= end
        )
        if i == 0 and opening is not None:
            guides.append(StillGuide(opening, 0, 1.0))
        guides.append(
            VideoConditionByReferenceLatent(
                guide[:, :, origin // temporal_scale : end // temporal_scale + 1],
                downscale_factor,
            )
        )
        if pin:
            guides.append(pin)
        for schedule, scale in ((sigmas[:2], sigmas[0].item()), (sigmas[1:], 0.0)):
            if len(schedule) < 2:
                continue
            noiser = GaussianNoiser(
                torch.Generator(device=device).manual_seed(seed + 100 * i + 2000)
            )
            chunk = _sample_window(
                tiled,
                chunk,
                guides,
                audio_latent,
                video_shape,
                origin,
                source_duration,
                temporal_scale,
                video_context,
                audio_context,
                scale,
                noiser,
                schedule,
                loop,
            ).latent
        previous = (origin // temporal_scale, chunk)
        output.append(chunk[:, :, lock:])
    return Result(
        replace(video_state, latent=torch.cat(output, dim=2), generated_keyframes=None),
        planes,
    )
