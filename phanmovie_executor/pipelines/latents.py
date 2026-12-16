"""Token sequences, causal coordinates and generated-keyframe extraction."""

from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import torch

from .geometry import VIDEO_SCALE


class VideoLatentShape(NamedTuple):
    batch: int
    channels: int
    frames: int
    height: int
    width: int

    @classmethod
    def from_torch_shape(cls, shape):
        return cls(*shape)

    def upscale(self, scale):
        return VideoLatentShape(
            self.batch,
            3,
            1 + (self.frames - 1) * scale.time,
            self.height * scale.height,
            self.width * scale.width,
        )

    def token_count(self):
        return self.frames * self.height * self.width

    def mask_shape(self):
        return self._replace(channels=1)

    def to_torch_shape(self):
        return torch.Size(self)


class AudioLatentShape(NamedTuple):
    batch: int
    channels: int
    frames: int
    mel_bins: int

    @classmethod
    def from_torch_shape(cls, shape):
        return cls(*shape)

    def token_count(self):
        return self.frames

    def mask_shape(self):
        return self._replace(channels=1, mel_bins=1)

    def to_torch_shape(self):
        return torch.Size(self)


class VideoPatchifier:
    @staticmethod
    def patchify(x):
        return x.flatten(2).transpose(1, 2)

    @staticmethod
    def unpatchify(x, output_shape):
        return x.transpose(1, 2).reshape(output_shape)

    @staticmethod
    def get_token_count(shape):
        return shape.frames * shape.height * shape.width

    @staticmethod
    def get_patch_grid_bounds(output_shape, device=None):
        axes = [torch.arange(n, device=device) for n in output_shape[2:]]
        start = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)
        return (
            torch.stack((start, start + 1), dim=-1)
            .unsqueeze(0)
            .expand(output_shape.batch, -1, -1, -1)
        )


class AudioPatchifier:
    hop_length = 160
    sample_rate = 16000
    audio_latent_downsample_factor = 4

    @staticmethod
    def patchify(x):
        return x.transpose(1, 2).flatten(2)

    @staticmethod
    def unpatchify(x, output_shape):
        return x.unflatten(
            -1, (output_shape.channels, output_shape.mel_bins)
        ).transpose(1, 2)

    @staticmethod
    def get_token_count(shape):
        return shape.frames

    def _get_audio_latent_time_in_sec(self, start, end, dtype, device):
        frames = torch.arange(start, end, device=device, dtype=dtype)
        return (frames * 4 - 3).clamp_min(0) * self.hop_length / self.sample_rate

    def get_patch_grid_bounds(self, output_shape, device=None):
        t = self._get_audio_latent_time_in_sec(
            0, output_shape.frames + 1, torch.float32, device
        )
        return t.unfold(0, 2, 1)[None, None].expand(output_shape.batch, -1, -1, -1)


def get_pixel_coords(latent_coords, scale_factors, causal_fix=False):
    result = torch.stack(
        [latent_coords[:, i] * s for i, s in enumerate(scale_factors)], dim=1
    )
    if causal_fix:
        result[:, 0] = (result[:, 0] - scale_factors.time + 1).clamp_min(0)
    return result


@dataclass(frozen=True)
class DenoiseMask:
    tensor: torch.Tensor
    values: torch.Tensor | None = None
    zero_index: int | None = None

    def compact(self, device):
        if self.tensor.device.type != "cpu":
            raise ValueError("Build token masks on the host before transferring them")
        values = self.tensor.unique(sorted=True)
        zero = values.tolist().index(0.0) if (values == 0).any() else None
        return DenoiseMask(self.tensor.to(device), values.to(device), zero)

    def with_same_values(self, tensor):
        return replace(self, tensor=tensor)

    def clone(self):
        return replace(self, tensor=self.tensor.clone())


@dataclass(frozen=True)
class LatentState:
    latent: torch.Tensor
    clean_latent: torch.Tensor
    positions: torch.Tensor
    denoise_mask: DenoiseMask
    attention_mask: torch.Tensor | None = None
    keyframes_mask: torch.Tensor | None = None
    generated_keyframe_layout: object = None
    generated_keyframes: torch.Tensor | None = None
    frozen: bool = False

    def clone(self):
        return replace(
            self,
            **{
                f.name: v.clone()
                for f in fields(self)
                if hasattr(v := getattr(self, f.name), "clone")
            },
        )


class LatentTools:
    def __init__(
        self, target_shape, patchifier, *, fps=None, scale_factors=VIDEO_SCALE
    ):
        self.target_shape, self.patchifier = target_shape, patchifier
        self.fps, self.scale_factors, self.causal_fix = fps, scale_factors, True

    @property
    def tokens_per_latent_frame(self):
        return self.target_shape.height * self.target_shape.width

    def create_initial_state(self, device, dtype, initial_latent=None):
        shape = self.target_shape
        x = (
            initial_latent
            if initial_latent is not None
            else torch.zeros(shape, device=device, dtype=dtype)
        )
        if tuple(x.shape) != tuple(shape):
            raise ValueError("Initial latent has the wrong grid size")
        tokens = self.patchifier.patchify(x).clone()
        grid = self.patchifier.get_patch_grid_bounds(shape, device)
        weights = torch.ones(*tokens.shape[:2], 1, dtype=torch.float32, device="cpu")
        marked = None
        if self.fps is not None:
            grid = get_pixel_coords(grid, self.scale_factors, True).float()
            grid[:, 0] /= self.fps
            marked = torch.zeros_like(weights, device=device)
            marked[:, : self.tokens_per_latent_frame] = 1.0
        return LatentState(
            tokens, tokens.clone(), grid, DenoiseMask(weights), keyframes_mask=marked
        )

    def clear_conditioning(self, state):
        layout = state.generated_keyframe_layout
        keys = None
        if layout is not None:
            key_shape = self.target_shape._replace(
                frames=len(layout.pixel_frame_indices)
            )
            start = layout.first_token
            keys = self.patchifier.unpatchify(
                state.latent[:, start : start + key_shape.token_count()], key_shape
            )
        n = self.patchifier.get_token_count(self.target_shape)
        mask = torch.ones_like(state.denoise_mask.tensor[:, :n])
        return replace(
            state,
            latent=state.latent[:, :n],
            clean_latent=state.clean_latent[:, :n],
            positions=state.positions[:, :, :n],
            denoise_mask=DenoiseMask(mask, mask.new_ones(1)),
            attention_mask=None,
            keyframes_mask=None,
            generated_keyframes=keys,
        )

    def unpatchify(self, state):
        unpack = self.patchifier.unpatchify
        return replace(
            state,
            latent=unpack(state.latent, self.target_shape),
            clean_latent=unpack(state.clean_latent, self.target_shape),
            denoise_mask=state.denoise_mask.with_same_values(
                unpack(state.denoise_mask.tensor, self.target_shape.mask_shape())
            ),
        )
