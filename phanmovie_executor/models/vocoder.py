"""Stereo waveform synthesis and 16 to 48 kHz bandwidth extension."""

import json
import math

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .loading import record_load


class PeriodicActivation(nn.Module):
    """Filtered SnakeBeta activation, evaluated at twice the input sample rate."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(channels))
        self.beta = nn.Parameter(torch.empty(channels))
        self.register_buffer("interpolation", torch.empty(1, 1, 12))
        self.register_buffer("decimation", torch.empty(1, 1, 12))

    def forward(self, x):
        channels = x.shape[1]
        twice = (
            F.conv_transpose1d(
                F.pad(x, (5, 5), mode="replicate"),
                self.interpolation.expand(channels, 1, -1),
                stride=2,
                groups=channels,
            )[..., 15:-15]
            * 2
        )
        period = self.alpha.exp().view(1, channels, 1)
        gain = (self.beta.exp().view(1, channels, 1) + 1e-9).reciprocal()
        wave = twice + gain * torch.sin(twice * period).square()
        return F.conv1d(
            F.pad(wave, (5, 6), mode="replicate"),
            self.decimation.expand(channels, 1, -1),
            stride=2,
            groups=channels,
        )


class WaveResidual(nn.Module):
    def __init__(self, width, kernel, dilations):
        super().__init__()
        self.convs1 = nn.ModuleList(
            nn.Conv1d(width, width, kernel, dilation=d, padding=d * (kernel // 2))
            for d in dilations
        )
        self.convs2 = nn.ModuleList(
            nn.Conv1d(width, width, kernel, padding=kernel // 2) for _ in dilations
        )
        self.acts1 = nn.ModuleList(PeriodicActivation(width) for _ in dilations)
        self.acts2 = nn.ModuleList(PeriodicActivation(width) for _ in dilations)

    def forward(self, x):
        for first, second, act, next_act in zip(
            self.convs1, self.convs2, self.acts1, self.acts2, strict=True
        ):
            x = x + second(next_act(first(act(x))))
        return x


class WaveGenerator(nn.Module):
    def __init__(self, config, mel_bins):
        super().__init__()
        if (
            config["resblock"] != "AMP1"
            or config["activation"] != "snakebeta"
            or not config["stereo"]
        ):
            raise ValueError("Expected stereo AMP1 vocoder weights")
        width = config["upsample_initial_channel"]
        kernels = config["resblock_kernel_sizes"]
        self.branches = len(kernels)
        self.conv_pre = nn.Conv1d(2 * mel_bins, width, 7, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for rate, kernel in zip(
            config["upsample_rates"], config["upsample_kernel_sizes"], strict=True
        ):
            self.ups.append(
                nn.ConvTranspose1d(
                    width, width // 2, kernel, stride=rate, padding=(kernel - rate) // 2
                )
            )
            width //= 2
            for size, dilations in zip(
                kernels, config["resblock_dilation_sizes"], strict=True
            ):
                self.resblocks.append(WaveResidual(width, size, dilations))
        self.act_post = PeriodicActivation(width)
        self.conv_post = nn.Conv1d(
            width, 2, 7, padding=3, bias=config["use_bias_at_final"]
        )

    def forward(self, spectrogram):
        x = self.conv_pre(spectrogram.flatten(1, 2))
        for i, up in enumerate(self.ups):
            x = up(x)
            branches = self.resblocks[i * self.branches : (i + 1) * self.branches]
            x = torch.stack([branch(x) for branch in branches]).mean(0)
        return self.conv_post(self.act_post(x))


class StereoVocoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        extension = config["bwe"]
        bins = extension["num_mels"]
        self.vocoder = WaveGenerator(config["vocoder"], bins)
        self.bwe_generator = WaveGenerator(extension, bins)
        self.hop = extension["hop_length"]
        self.fft = extension["n_fft"]
        self.output_sampling_rate = extension["output_sampling_rate"]
        self.ratio = self.output_sampling_rate // extension["input_sampling_rate"]
        self.register_buffer("fourier", torch.empty(self.fft + 2, 1, self.fft))
        self.register_buffer("mel", torch.empty(bins, self.fft // 2 + 1))

    @classmethod
    def load(cls, path, dtype, device):
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            config = json.loads(weights.metadata()["config"])["vocoder"]
            with torch.device("meta"):
                net = cls(config)
            state = {}
            for key in weights.keys():
                if (
                    not key.startswith("vocoder.")
                    or key == "vocoder.mel_stft.stft_fn.inverse_basis"
                ):
                    continue
                dest = key.removeprefix("vocoder.")
                for old, new in (
                    (".act.alpha", ".alpha"),
                    (".act.beta", ".beta"),
                    (".downsample.lowpass.filter", ".decimation"),
                    (".upsample.filter", ".interpolation"),
                    ("mel_stft.stft_fn.forward_basis", "fourier"),
                    ("mel_stft.mel_basis", "mel"),
                ):
                    dest = dest.replace(old, new)
                state[dest] = weights.get_tensor(key).to(device=device, dtype=dtype)
        net.load_state_dict(state, assign=True, strict=True)

        # Sample the Hann-windowed sinc kernel on CPU before moving to the audio device.
        radius = math.ceil(6 / 0.99)
        time = (
            torch.arange(2 * radius * net.ratio + 1, dtype=torch.float32) / net.ratio
            - radius
        ) * 0.99
        window = torch.cos(time.clamp(-6, 6) * math.pi / 6 / 2).square()
        kernel = (torch.sinc(time) * window * 0.99 / net.ratio).view(1, 1, -1)
        net.register_buffer("sinc", kernel.to(device=device), persistent=False)
        net.radius = radius
        record_load("VocoderConfigurator")
        return net.eval()

    def forward(self, mel):
        with torch.autocast(device_type=mel.device.type, dtype=torch.float32):
            low = self.vocoder(mel.float().transpose(-1, -2)).clamp(-1, 1)
            batch, channels, samples = low.shape
            low = F.pad(low, (0, -samples % self.hop))
            stft = F.conv1d(
                F.pad(low.flatten(0, 1)[:, None], (self.fft - self.hop, 0)),
                self.fourier,
                stride=self.hop,
            )
            real, imag = stft.chunk(2, dim=1)
            magnitude = (real.square() + imag.square()).sqrt()
            envelope = (
                (self.mel @ magnitude)
                .clamp_min(1e-5)
                .log()
                .unflatten(0, (batch, channels))
            )
            detail = self.bwe_generator(envelope)
            sinc = self.sinc.to(low).expand(channels, 1, -1)
            smooth = (
                F.conv_transpose1d(
                    F.pad(low, (self.radius, self.radius), mode="replicate"),
                    sinc,
                    stride=self.ratio,
                    groups=channels,
                )
                * self.ratio
            )
            offset = 2 * self.radius * self.ratio
            return (
                (detail + smooth[..., offset : offset + detail.shape[-1]])
                .clamp(-1, 1)[..., : samples * self.ratio]
                .to(mel.dtype)
            )
