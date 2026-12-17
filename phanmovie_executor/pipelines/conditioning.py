"""Place reference tokens and generated keyframe slots on the audio/video canvas."""

from dataclasses import dataclass, replace

import torch

from .latents import DenoiseMask, VideoLatentShape, get_pixel_coords


def extend_keyframes_mask(state, count, marked):
    mask = state.keyframes_mask
    if mask is None:
        if not marked:
            return None
        mask = torch.zeros_like(state.denoise_mask.tensor, device=state.latent.device)
    return torch.cat(
        (mask, mask.new_full((mask.size(0), count, 1), float(marked))), dim=1
    )


def update_attention_mask(
    latent_state,
    attention_mask,
    num_noisy_tokens,
    num_new_tokens,
    batch_size,
    device,
    dtype,
):
    old = latent_state.attention_mask
    if attention_mask is None and old is None:
        return None
    n = latent_state.latent.size(1)
    full = n + num_new_tokens
    result = torch.zeros(batch_size, full, full, device=device, dtype=dtype)
    result[:, :n, :n] = 1.0 if old is None else old
    result[:, n:, n:] = 1.0
    strength = torch.as_tensor(
        1.0 if attention_mask is None else attention_mask, device=device, dtype=dtype
    )
    cross = strength.expand(batch_size, num_new_tokens)
    result[:, :num_noisy_tokens, n:] = cross[:, None, :]
    result[:, n:, :num_noisy_tokens] = cross[:, :, None]
    return result


def append_tokens(
    state, tools, initial, clean, positions, noise, *, marked=False, layout=None
):
    b, count = initial.shape[:2]
    mask = torch.full(
        (b, count, 1),
        noise,
        device="cpu",
        dtype=initial.dtype if not marked else state.denoise_mask.tensor.dtype,
    )
    attention = update_attention_mask(
        state,
        None,
        tools.target_shape.token_count(),
        count,
        b,
        initial.device,
        initial.dtype,
    )
    return replace(
        state,
        latent=torch.cat((state.latent, initial), 1),
        clean_latent=torch.cat((state.clean_latent, clean), 1),
        positions=torch.cat((state.positions, positions), 2),
        denoise_mask=DenoiseMask(torch.cat((state.denoise_mask.tensor, mask), 1)),
        attention_mask=attention,
        keyframes_mask=extend_keyframes_mask(state, count, marked),
        generated_keyframe_layout=layout
        if layout is not None
        else state.generated_keyframe_layout,
    )


@dataclass(frozen=True)
class SlotLayout:
    pixel_frame_indices: tuple
    tokens_per_keyframe: int
    first_token: int

    @property
    def num_tokens(self):
        return len(self.pixel_frame_indices) * self.tokens_per_keyframe

    @property
    def num_keyframes(self):
        return len(self.pixel_frame_indices)

    @property
    def token_slice(self):
        return slice(self.first_token, self.first_token + self.num_tokens)


class VideoGeneratedKeyframeSlots:
    def __init__(self, pixel_frame_indices, initial_keyframes=None):
        self.frames = tuple(pixel_frame_indices)
        if (
            not self.frames
            or sorted(set(self.frames)) != list(self.frames)
            or self.frames[0] < 0
        ):
            raise ValueError(
                "Keyframe indices must be unique, increasing and nonnegative"
            )
        self.initial = initial_keyframes

    def apply_to(self, latent_state, latent_tools):
        s, t = latent_state, latent_tools
        shape = t.target_shape._replace(frames=len(self.frames))
        if (
            self.frames[-1] >= t.target_shape.upscale(t.scale_factors).frames
            or s.generated_keyframe_layout is not None
        ):
            raise ValueError(
                "Keyframe slots must lie inside the clip and be supplied together"
            )
        if self.initial is not None and tuple(self.initial.shape) != tuple(shape):
            raise ValueError(
                "Generated keyframe latent dimensions disagree with the target clip"
            )
        plane = (
            s.latent.new_zeros(shape)
            if self.initial is None
            else self.initial.to(s.latent)
        )
        tokens = t.patchifier.patchify(plane)
        locations = t.patchifier.get_patch_grid_bounds(shape, plane.device)
        positions = get_pixel_coords(locations, t.scale_factors, False).float()
        spans = torch.as_tensor(self.frames, device=plane.device).repeat_interleave(
            t.tokens_per_latent_frame
        )
        positions[:, 0] = torch.stack((spans, spans + 1), dim=-1).float() / t.fps
        layout = SlotLayout(self.frames, t.tokens_per_latent_frame, s.latent.size(1))
        return append_tokens(
            s,
            t,
            tokens,
            torch.zeros_like(tokens),
            positions,
            1.0,
            marked=True,
            layout=layout,
        )


class VideoConditionByReferenceLatent:
    def __init__(
        self,
        latent,
        downscale_factor=1,
        strength=1.0,
        temporal_scale_factor=1,
        first_latent_frame=0,
    ):
        self.latent, self.downscale_factor, self.strength = (
            latent,
            downscale_factor,
            strength,
        )
        self.first_latent_frame, self.temporal_scale_factor = (
            first_latent_frame,
            temporal_scale_factor,
        )

    def apply_to(self, latent_state, latent_tools):
        t = latent_tools
        tokens = t.patchifier.patchify(self.latent)
        grid = t.patchifier.get_patch_grid_bounds(
            VideoLatentShape(*self.latent.shape), tokens.device
        )
        if self.first_latent_frame:
            grid = grid.clone()
            grid[:, 0] += self.first_latent_frame
        pos = get_pixel_coords(grid, t.scale_factors, t.causal_fix).float()
        pos[:, 0] /= t.fps / self.temporal_scale_factor
        if self.temporal_scale_factor != 1:
            pos[:, 0] = (
                pos[:, 0]
                - (self.temporal_scale_factor - 1)
                * latent_state.positions[:, 0, :1, 1:2]
            ).clamp_min(0)
        pos[:, 1:] *= self.downscale_factor
        return append_tokens(
            latent_state, t, torch.zeros_like(tokens), tokens, pos, 1 - self.strength
        )


class AudioConditionByReferenceLatent:
    def __init__(self, tokens, positions, strength=1.0):
        self.patchified, self.positions, self.strength = tokens, positions, strength

    def apply_to(self, latent_state, latent_tools):
        return append_tokens(
            latent_state,
            latent_tools,
            torch.zeros_like(self.patchified),
            self.patchified,
            self.positions,
            1 - self.strength,
        )


class ConditioningItemAttentionStrengthWrapper:
    def __init__(self, conditioning, attention_mask):
        self.conditioning, self.attention_mask = conditioning, attention_mask

    def apply_to(self, latent_state, latent_tools):
        output = self.conditioning.apply_to(latent_state, latent_tools)
        delta = output.latent.size(1) - latent_state.latent.size(1)
        if not delta:
            return output
        mask = update_attention_mask(
            latent_state,
            self.attention_mask,
            latent_tools.target_shape.token_count(),
            delta,
            output.latent.size(0),
            output.latent.device,
            output.latent.dtype,
        )
        return replace(output, attention_mask=mask)


@dataclass(frozen=True)
class LatentReplacement:
    latent: torch.Tensor
    index: int
    strength: float

    def apply_to(self, latent_state, latent_tools):
        span = latent_tools.patchifier.patchify(self.latent)
        start = latent_tools.patchifier.get_token_count(
            latent_tools.target_shape._replace(frames=self.index)
        )
        stop = start + span.size(1)
        if self.index < 0 or stop > latent_tools.target_shape.token_count():
            raise ValueError("Replacement extends outside the generated latent")
        result = latent_state.clone()
        result.clean_latent[:, start:stop] = span
        result.denoise_mask.tensor[:, start:stop] = 1 - self.strength
        return result


@dataclass(frozen=True)
class StillGuide:
    latent: torch.Tensor
    frame: int
    strength: float

    def apply_to(self, latent_state, latent_tools):
        tools = latent_tools
        tokens = tools.patchifier.patchify(self.latent)
        grid = tools.patchifier.get_patch_grid_bounds(
            VideoLatentShape(*self.latent.shape), tokens.device
        )
        positions = get_pixel_coords(
            grid, tools.scale_factors, self.frame == 0 and tools.causal_fix
        ).float()
        positions[:, 0, ..., 0] += self.frame
        positions[:, 0, ..., 1] = positions[:, 0, ..., 0] + 1
        positions[:, 0] /= tools.fps
        return append_tokens(
            latent_state,
            tools,
            torch.zeros_like(tokens),
            tokens,
            positions,
            1 - self.strength,
        )


@dataclass(frozen=True)
class DecodeKeyframes:
    latents: torch.Tensor
    pixel_frame_indices: torch.Tensor
    clip_start_frame: int = 0

    def validate(self, *, num_frames):
        positions = self.pixel_frame_indices
        if (
            self.latents.ndim != 5
            or positions.ndim != 1
            or positions.numel() != self.latents.size(2)
        ):
            raise ValueError("Expected one pixel-frame index for every keyframe latent")
        if positions.numel() == 0 or (positions[1:] <= positions[:-1]).any():
            raise ValueError("Generated keyframes must be ordered and distinct")
        if (
            self.clip_start_frame == 0
            and ((positions < 0) | (positions >= num_frames)).any()
        ):
            raise ValueError("Generated keyframes fall outside the clip")


def decode_keyframes_from_slots(latents, positions, num_frames):
    if latents is None:
        return None
    selected = [i for i, frame in enumerate(positions) if 0 <= frame < num_frames]
    if not selected:
        return None
    return DecodeKeyframes(
        latents[:, :, selected],
        torch.tensor([positions[i] for i in selected], dtype=torch.int64),
    )


def assert_stage_supports_generated_keyframes(stage):
    if not stage.supports_generated_keyframes:
        raise ValueError(
            "The transformer checkpoint lacks generated keyframe embeddings"
        )


def assert_generated_keyframes_request(decode, slots, stage):
    if slots:
        assert_stage_supports_generated_keyframes(stage)
    elif decode:
        raise ValueError("Keyframe decoding requires at least one generated keyframe")
