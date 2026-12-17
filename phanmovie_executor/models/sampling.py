"""Noise interpolation and resolution-dependent flow timesteps for two-stage sampling."""

import logging
import math
from dataclasses import replace

import torch
from tqdm import tqdm


def _steps(schedule):
    count = len(schedule) - 1
    logging.getLogger(__name__).info("Running denoising loop (%d steps)", count)
    return tqdm(range(count))


def flow_sigmas(steps, tokens=4096):
    if steps < 1:
        raise ValueError("steps must be positive")
    if steps == 1:
        return torch.tensor([1.0, 0.0], dtype=torch.float32)
    shift = 0.95 + (tokens - 1024) * (2.05 - 0.95) / (4096 - 1024)
    grid = torch.linspace(1, 0, steps + 1, dtype=torch.float32)
    odds = grid[:-1].reciprocal() - 1
    # Keep the original rounding while float32 can resolve the first nonzero
    # odds (1 / (steps - 1)) against the gain.
    if shift < -math.log(torch.finfo(grid.dtype).eps * (steps - 1)):
        gain = math.exp(shift)
        remaining = 1 - gain / (gain + odds)
    else:
        # 1 - shifted = odds / (gain + odds). Its common factor 1/gain
        # cancels in the terminal normalization, even when exp(shift) overflows.
        remaining = odds / (1 + odds * math.exp(-shift))
    grid[:-1] = 1 - remaining / (remaining[-1] / 0.9)
    return grid


class GaussianNoiser:
    def __init__(self, generator):
        self.generator = generator

    def __call__(self, state, noise_scale=1.0):
        x = state.latent
        sample = torch.randn(
            x.shape, device=x.device, dtype=x.dtype, generator=self.generator
        )
        mixed = torch.lerp(x.float(), sample.float(), noise_scale)
        conditioned = torch.lerp(
            state.clean_latent.float(), mixed, state.denoise_mask.tensor
        )
        return replace(state, latent=conditioned.to(x.dtype))


def euler_denoise(
    sigmas,
    video_state,
    audio_state,
    transformer,
    denoiser,
    v_context=None,
    a_context=None,
):
    """Integrate the flow along the schedule, pinning the conditioned portion of each token."""
    state = video_state if video_state is not None else audio_state
    host = sigmas.detach().to("cpu")
    schedule = sigmas.to(state.latent.device)
    states = [video_state, audio_state]
    for i in _steps(host):
        results = denoiser(transformer, *states, schedule, i, v_context, a_context)
        sigma = host[i].float().item()
        if not sigma:
            raise ValueError("A zero sigma is only valid at the end of the schedule")
        dt = host[i + 1] - host[i]
        for j, (s, result) in enumerate(zip(states, results, strict=True)):
            if result is None or s is None:
                continue
            mask = s.denoise_mask.tensor
            estimate = (
                result.denoised * mask + s.clean_latent.float() * (1 - mask)
            ).to(result.denoised.dtype)
            sample = s.latent.float()
            velocity = ((sample - estimate.float()) / sigma).to(s.latent.dtype)
            states[j] = replace(
                s, latent=(sample + dt * velocity.float()).to(s.latent.dtype)
            )
    return tuple(states)


def ancestral_sampler_kwargs(seed, dtype, offset, *, eta=1.0):
    """Use a distinct noise stream per denoising pass and consecutive window."""
    from itertools import count
    from phanmovie_executor.pipelines.geometry import VideoAudio

    seeds = count(seed + offset)

    def integrate(
        sigmas,
        video_state,
        audio_state,
        transformer,
        denoiser,
        v_context=None,
        a_context=None,
    ):
        states = [video_state, audio_state]
        device = next(state.latent.device for state in states if state is not None)
        random = torch.Generator(device=device).manual_seed(next(seeds))
        host = sigmas.detach().to("cpu", torch.float32)
        schedule = sigmas.to(device)
        for index in _steps(host):
            sigma, target = host[index:index+2]
            estimates = denoiser(
                transformer, *states, schedule, index, v_context, a_context
            )
            final = target.item() == 0
            if not final:
                down = target * (1 + (target / sigma - 1) * eta)
                ratio = down / sigma
                signal = (1 - target) / (1 - down)
                renoise = (
                    (
                        target.square()
                        - down.square() * (1 - target).square() / (1 - down).square()
                    )
                    .clamp_min(0)
                    .sqrt()
                )
            for channel, (state, estimate) in enumerate(
                zip(states, estimates, strict=True)
            ):
                if state is None or estimate is None or estimate.denoised is None:
                    continue
                mask = state.denoise_mask.tensor
                fixed = state.clean_latent.float() * (1 - mask)
                clean = estimate.denoised.float() * mask + fixed
                if final:
                    sample = clean
                else:
                    z = state.latent
                    noise = torch.randn(
                        z.shape, dtype=z.dtype, device=device, generator=random
                    )
                    drift = ratio * z.float() + (1 - ratio) * clean
                    sample = (signal * drift + noise.float() * renoise) * mask + fixed
                states[channel] = replace(state, latent=sample.to(dtype))
            if final:
                break
        return VideoAudio(*states)

    return {"loop": integrate}
