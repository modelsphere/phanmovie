"""Causal stereo log-mel autoencoder for the LTX-2.5 split checkpoint."""

import json

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .loading import record_load


def _activated(x):
    return F.silu(x / (x.square().mean(dim=1, keepdim=True) + 1e-6).sqrt())


class CausalConv(nn.Module):
    def __init__(self, inputs, outputs, kernel=3):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel)
        self.pad = (kernel // 2, kernel // 2, kernel - 1, 0)

    def forward(self, x):
        return self.conv(F.pad(x, self.pad))


class Residual(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv1 = CausalConv(inputs, outputs)
        self.conv2 = CausalConv(outputs, outputs)
        self.nin_shortcut = (
            nn.Identity() if inputs == outputs else CausalConv(inputs, outputs, 1)
        )

    def forward(self, x):
        update = self.conv1(_activated(x))
        return self.nin_shortcut(x) + self.conv2(_activated(update))


class ResolutionLevel(nn.Module):
    def __init__(self, inputs, width, blocks, *, expand, resize):
        super().__init__()
        self.block = nn.Sequential(
            Residual(inputs, width),
            *(Residual(width, width) for _ in range(blocks - 1)),
        )
        self.expand = expand
        self.resize = resize
        if resize:
            if expand:
                self.upsample = nn.ModuleDict({"conv": CausalConv(width, width)})
            else:
                self.downsample = nn.ModuleDict(
                    {"conv": nn.Conv2d(width, width, 3, stride=2)}
                )

    def forward(self, x):
        x = self.block(x)
        if not self.resize:
            return x
        if self.expand:
            return self.upsample["conv"](
                F.interpolate(x, scale_factor=2, mode="nearest")
            )[:, :, 1:]
        return self.downsample["conv"](F.pad(x, (0, 1, 2, 0)))


class AudioVAE(nn.Module):
    def __init__(self, config, *, decode):
        super().__init__()
        self.decode = decode
        model = config["model"]["params"]
        layout = model["ddconfig"]
        if (
            layout["causality_axis"] != "height"
            or layout["norm_type"] != "pixel"
            or layout["mid_block_add_attention"]
            or layout["attn_resolutions"]
            or not layout["double_z"]
        ):
            raise ValueError("Unsupported audio autoencoder layout")
        widths = [layout["ch"] * m for m in layout["ch_mult"]]
        count = layout["num_res_blocks"]
        channels = layout["z_channels"]
        top = widths[-1]
        self.mel_bins = layout["mel_bins"]
        self.sample_rate = model["sampling_rate"]
        stft = config["preprocessing"]["stft"]
        self.hop = stft["hop_length"]
        self.fft = stft["filter_length"]

        self.conv_in = CausalConv(
            channels if decode else layout["in_channels"], top if decode else widths[0]
        )
        self.conv_out = CausalConv(
            widths[0] if decode else top, layout["out_ch"] if decode else channels * 2
        )
        self.mid = nn.Sequential()
        for name in ("block_1", "block_2"):
            self.mid.add_module(name, Residual(top, top))
        self.register_buffer(
            "mean", torch.empty(channels * (self.mel_bins // 2 ** (len(widths) - 1)))
        )
        self.register_buffer("std", torch.empty_like(self.mean))
        if decode:
            self.up = nn.ModuleList(
                [
                    ResolutionLevel(
                        widths[min(i + 1, len(widths) - 1)],
                        width,
                        count + 1,
                        expand=True,
                        resize=i > 0,
                    )
                    for i, width in enumerate(widths)
                ]
            )
        else:
            self.down = nn.Sequential(
                *[
                    ResolutionLevel(
                        widths[max(i - 1, 0)],
                        width,
                        count,
                        expand=False,
                        resize=i + 1 < len(widths),
                    )
                    for i, width in enumerate(widths)
                ]
            )

    @classmethod
    def load(cls, path, dtype, device, *, decode):
        part = "audio_vae.decoder." if decode else "audio_vae.encoder."
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            config = json.loads(weights.metadata()["config"])["audio_vae"]
            with torch.device("meta"):
                model = cls(config, decode=decode)
            keys = {
                k.removeprefix(part): k for k in weights.keys() if k.startswith(part)
            }
            keys.update(
                mean="audio_vae.per_channel_statistics.mean-of-means",
                std="audio_vae.per_channel_statistics.std-of-means",
            )
            state = {
                k: weights.get_tensor(src).to(device=device, dtype=dtype)
                for k, src in keys.items()
            }
        model.load_state_dict(state, assign=True, strict=True)
        record_load(
            "AudioDecoderConfigurator" if decode else "AudioEncoderConfigurator"
        )
        return model.eval()

    def _scale(self, x):
        channels, bins = x.shape[1], x.shape[3]
        tokens = x.transpose(1, 2).flatten(2)
        scaled = (
            tokens * self.std + self.mean
            if self.decode
            else (tokens - self.mean) / self.std
        )
        return scaled.unflatten(2, (channels, bins)).transpose(1, 2)

    def forward(self, x):
        if self.decode:
            x = self.mid(self.conv_in(self._scale(x)))
            for level in reversed(self.up):
                x = level(x)
            return self.conv_out(_activated(x))
        x = self.mid(self.down(self.conv_in(x)))
        return self._scale(self.conv_out(_activated(x)).chunk(2, dim=1)[0])

    def encode_waveform(self, waveform, sampling_rate):
        import torchaudio

        weight = self.conv_in.conv.weight
        samples = waveform.to(device=weight.device)
        samples = torchaudio.functional.resample(
            samples, sampling_rate, self.sample_rate
        )
        transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.fft,
            hop_length=self.hop,
            n_mels=self.mel_bins,
            f_max=self.sample_rate / 2,
            power=1.0,
            norm="slaney",
            mel_scale="slaney",
        ).to(weight.device)
        mel = transform(samples).clamp_min(1e-5).log().transpose(-2, -1).contiguous()
        return self(mel.to(weight.dtype))
