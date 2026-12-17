"""Causal RGB reference encoder for the LTX-2.5 video checkpoint."""

import json
import math
from itertools import product
from typing import NamedTuple

import torch
from einops import rearrange
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .loading import record_load


class ScaleFactors(NamedTuple):
    time: int
    height: int
    width: int


def _activation(x):
    return F.silu(x / (x.square().mean(1, keepdim=True) + 1e-8).sqrt())


class CausalConv3d(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv3d(inputs, outputs, 3, padding=(0, 1, 1))

    def forward(self, x):
        padded = torch.cat((x[:, :, :1].expand(-1, -1, 2, -1, -1), x), dim=2)
        return self.conv(padded.contiguous(memory_format=torch.channels_last_3d))


class VideoResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = CausalConv3d(width, width)
        self.conv2 = CausalConv3d(width, width)

    def forward(self, x):
        return x + self.conv2(_activation(self.conv1(_activation(x))))


class Compress(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.stride = stride
        self.conv = CausalConv3d(inputs, outputs // math.prod(stride))
        self.group = inputs * math.prod(stride) // outputs

    def pack(self, x):
        t, h, w = self.stride
        return rearrange(x, "b c (f t) (y h) (x w) -> b (c t h w) f y x", t=t, h=h, w=w)

    def forward(self, x):
        if self.stride[0] == 2:
            x = torch.cat((x[:, :, :1], x), dim=2)
        skip = self.pack(x).unflatten(1, (-1, self.group)).mean(2)
        return (self.pack(self.conv(x)) + skip).contiguous(
            memory_format=torch.channels_last_3d
        )


class VideoEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if (
            config["latent_log_var"] != "constant"
            or config["norm_layer"] != "pixel_norm"
        ):
            raise ValueError(
                "Expected a constant-variance pixel-normalized LTX video encoder"
            )
        self.patch_size = config["patch_size"]
        self.latent_channels = config["out_channels"]
        channels = config["base_channels"]
        self.conv_in = CausalConv3d(
            config["in_channels"] * self.patch_size**2, channels
        )
        blocks = []
        compressions = {
            "compress_time_res": (2, 1, 1),
            "compress_space_res": (1, 2, 2),
            "compress_all_res": (2, 2, 2),
        }
        scale = (1, self.patch_size, self.patch_size)
        for kind, params in config["blocks"]:
            if kind == "res_x":
                blocks.append(
                    nn.Sequential(
                        *(VideoResidual(channels) for _ in range(params["num_layers"]))
                    )
                )
            else:
                stride = compressions[kind]
                outputs = channels * params.get("multiplier", 2)
                blocks.append(Compress(channels, outputs, stride))
                channels = outputs
                scale = tuple(a * b for a, b in zip(scale, stride, strict=True))
        self.video_scale_factors = ScaleFactors(*scale)
        self.down_blocks = nn.Sequential(*blocks)
        self.conv_out = CausalConv3d(channels, self.latent_channels + 1)
        self.register_buffer("mean", torch.empty(self.latent_channels))
        self.register_buffer("std", torch.empty_like(self.mean))

    @classmethod
    def load(cls, checkpoint, dtype, device):
        with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
            config = json.loads(weights.metadata()["config"])["vae"]["encoder"]
            with torch.device("meta"):
                model = cls(config)
            keys = set(weights.keys())
            prefix = "" if "encoder.conv_in.conv.weight" in keys else "vae."
            encoder = prefix + "encoder."
            mapping = {
                k[len(encoder) :].replace(".res_blocks.", "."): k
                for k in keys
                if k.startswith(encoder)
            }
            mapping["mean"] = prefix + "per_channel_statistics.mean-of-means"
            mapping["std"] = prefix + "per_channel_statistics.std-of-means"
            state = {}
            for k, raw in mapping.items():
                weight = weights.get_tensor(raw)
                fmt = (
                    torch.channels_last_3d
                    if weight.ndim == 5
                    else torch.contiguous_format
                )
                state[k] = weight.to(device=device, dtype=dtype, memory_format=fmt)
        model.load_state_dict(state, strict=True, assign=True)
        record_load("VideoEncoderConfigurator")
        return model.eval()

    def forward(self, video):
        frames = (
            video.size(2) - 1
        ) // self.video_scale_factors.time * self.video_scale_factors.time + 1
        tiles = rearrange(
            video[:, :, :frames],
            "b c t (y h) (x w) -> b (c w h) t y x",
            h=self.patch_size,
            w=self.patch_size,
        )
        x = self.down_blocks(
            self.conv_in(tiles.contiguous(memory_format=torch.channels_last_3d))
        )
        means = self.conv_out(_activation(x))[:, : self.latent_channels]
        return (
            (means - self.mean.view(1, -1, 1, 1, 1)) / self.std.view(1, -1, 1, 1, 1)
        ).contiguous()

    def tiled_encode(self, video, tiling_config=None):
        weight = self.conv_in.conv.weight
        if tiling_config is None:
            return self(video.to(weight))
        scale = self.video_scale_factors
        grid = (
            (video.shape[2] - 1) // scale.time + 1,
            video.shape[3] // scale.height,
            video.shape[4] // scale.width,
        )
        axes = []
        normalize = False
        for axis, (split, size, stride) in enumerate(
            zip(
                tiling_config.to_splitters(scale, causal_temporal=True),
                grid,
                scale,
                strict=True,
            )
        ):
            intervals = []
            total = torch.zeros(size)
            for region in split(size).intervals:
                begin, end = region.start, region.end
                length = end - begin
                left, right = (
                    min(region.left_ramp, length),
                    min(region.right_ramp, length),
                )
                mask = torch.ones(length)
                if left:
                    mask[:left] = (
                        torch.linspace(0, 1, left + 1)[:-1]
                        if axis == 0
                        else torch.linspace(0, 1, left + 2)[1:-1]
                    )
                if right:
                    mask[-right:] *= torch.linspace(1, 0, right + 2)[1:-1]
                total[begin:end] += mask
                pixels = slice(
                    begin * stride,
                    (end - 1) * stride + 1 if axis == 0 else end * stride,
                )
                intervals.append((pixels, slice(begin, end), mask.to(weight.device)))
            axes.append(intervals)
            normalize |= not torch.allclose(
                total, torch.ones_like(total), atol=1e-5, rtol=0
            )
        output = weight.new_zeros((video.shape[0], self.latent_channels, *grid))
        divisor = weight.new_zeros(grid) if normalize else None
        for time, height, width in product(*axes):
            part = self(video[:, :, time[0], height[0], width[0]].to(weight))
            mt, mh, mw = time[2][:, None, None], height[2][:, None], width[2]
            dest = (time[1], height[1], width[1])
            output[(..., *dest)] += part.float() * mt * mh * mw
            if normalize:
                divisor[dest] += mt * mh * mw
        return output if divisor is None else output / divisor.clamp_min(1e-8)
