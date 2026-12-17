"""Spatial and causal temporal 2x refinement of normalized LTX-2.5 video latents."""

import json

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .loading import record_load


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv3d(width, width, 3, padding=1)
        self.conv2 = nn.Conv3d(width, width, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, width)
        self.norm2 = nn.GroupNorm(32, width)

    def forward(self, features):
        update = F.silu(self.norm1(self.conv1(features)))
        return F.silu(features + self.norm2(self.conv2(update)))


class LatentUpscaler(nn.Module):
    def __init__(self, config):
        super().__init__()
        spatial = config["spatial_upsample"]
        self.temporal = config["temporal_upsample"]
        if (
            config["dims"] != 3
            or spatial == self.temporal
            or (
                spatial
                and (config["spatial_scale"] != 2 or config["rational_resampler"])
            )
        ):
            raise ValueError(
                "Expected an LTX-2.5 spatial or temporal 2x upscaler checkpoint"
            )
        channels = config["in_channels"]
        width = config["mid_channels"]
        depth = config["num_blocks_per_stage"]
        self.initial_conv = nn.Conv3d(channels, width, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, width)
        self.res_blocks = nn.Sequential(*(_Residual(width) for _ in range(depth)))
        if self.temporal:
            expand = nn.Conv3d(width, width * 2, 3, padding=1)
        else:
            expand = nn.Conv2d(width, width * 4, 3, padding=1)
        self.upsampler = nn.Sequential(expand)
        self.post_upsample_res_blocks = nn.Sequential(
            *(_Residual(width) for _ in range(depth))
        )
        self.final_conv = nn.Conv3d(width, channels, 3, padding=1)

    @classmethod
    def load(cls, checkpoint, *, device, dtype):
        with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
            config = json.loads(weights.metadata()["config"])
            with torch.device("meta"):
                net = cls(config)
            state = {
                key: weights.get_tensor(key).to(device=device, dtype=dtype)
                for key in weights.keys()
            }
        net.load_state_dict(state, strict=True, assign=True)
        record_load("LatentUpsamplerConfigurator")
        return net.eval()

    def forward(self, latent):
        features = self.res_blocks(F.silu(self.initial_norm(self.initial_conv(latent))))
        batch, width, frames, height, columns = features.shape
        if self.temporal:
            pairs = self.upsampler(features).reshape(
                batch, width, 2, frames, height, columns
            )
            # The causal first frame has a single output sample.
            expanded = pairs.transpose(2, 3).flatten(2, 3)[:, :, 1:]
        else:
            planes = features.transpose(1, 2).reshape(
                batch * frames, width, height, columns
            )
            planes = F.pixel_shuffle(self.upsampler(planes), 2)
            expanded = planes.unflatten(0, (batch, frames)).transpose(1, 2)
        return self.final_conv(self.post_upsample_res_blocks(expanded))


class UpscaleVideo:
    """Run the upscaler in the raw VAE latent space; retain weights only for a resident pool."""

    def __init__(self, vae_path, checkpoint, dtype, device):
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.device = device
        self.model = None
        with safe_open(str(vae_path), framework="pt", device="cpu") as weights:

            def statistic(name):
                key = "per_channel_statistics." + name
                if key not in weights.keys():
                    key = "vae." + key
                return (
                    weights.get_tensor(key)
                    .reshape(1, -1, 1, 1, 1)
                    .to(device=device, dtype=dtype)
                )

            self.mean = statistic("mean-of-means")
            self.std = statistic("std-of-means")

    def preload(self):
        if self.model is None:
            self.model = LatentUpscaler.load(
                self.checkpoint, device=self.device, dtype=self.dtype
            )
        return self

    def __call__(self, latent):
        model = self.model
        if model is None:
            model = LatentUpscaler.load(
                self.checkpoint, device=self.device, dtype=self.dtype
            )
        return (model(latent * self.std + self.mean) - self.mean) / self.std
