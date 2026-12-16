"""Waveform input and output for reference conditioning and generated audio."""

from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch

from .audio_vae import AudioVAE
from .vocoder import StereoVocoder


@dataclass(frozen=True)
class Audio:
    waveform: torch.Tensor
    sampling_rate: int

    def to(self, **kwargs):
        return replace(self, waveform=self.waveform.to(**kwargs))


class AudioConditioner:
    def __init__(self, path, dtype, device):
        self.path, self.dtype, self.device = path, dtype, device
        self.encoder = None

    def preload(self):
        if self.encoder is None:
            self.encoder = AudioVAE.load(
                self.path, self.dtype, self.device, decode=False
            )
        return self

    def __call__(self, waveform, sampling_rate):
        encoder = self.encoder or AudioVAE.load(
            self.path, self.dtype, self.device, decode=False
        )
        if waveform.shape[1] == 1:
            waveform = waveform.expand(-1, 2, -1)
        return encoder.encode_waveform(waveform, sampling_rate)


class AudioDecoder:
    def __init__(self, path, dtype, device):
        self.path, self.dtype, self.device = path, dtype, torch.device(device)
        self.models = None

    def _load(self):
        vae = AudioVAE.load(self.path, self.dtype, self.device, decode=True)
        precision = self.dtype if self.device.type == "cuda" else torch.float32
        return vae, StereoVocoder.load(self.path, precision, self.device)

    def preload(self):
        if self.models is None:
            self.models = self._load()
        return self

    def __call__(self, latent):
        context = (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with context:
            vae, vocoder = self.models or self._load()
            spec = vae(latent.to(device=self.device, dtype=self.dtype))
            waveform = vocoder(spec).squeeze(0).float()
            return Audio(waveform, vocoder.output_sampling_rate)
