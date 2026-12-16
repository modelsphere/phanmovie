"""Lifecycle of the video diffusion decoder for single-GPU jobs and resident workers."""

import logging
from typing import NamedTuple

from phanmovie_executor.models.video_decoder import DiffusionDecoder


class OwnedSingleFrames(NamedTuple):
    indices: list
    planes: object
    gather: object


class VideoDecoder:
    def __init__(self, path, dtype, device, *, diffvae_optimization=None, **options):
        self.checkpoint_path = str(path)
        self.diffvae_optimization = diffvae_optimization or "chunked_eager"
        self._device, self._dtype = device, dtype

    def load(self, dtype=None):
        return DiffusionDecoder.load(
            self.checkpoint_path, dtype or self._dtype, self._device
        )

    def __call__(
        self,
        latent,
        tiling_config=None,
        generator=None,
        *,
        keyframes=None,
        device_fn=None,
        dtype=None,
    ):
        logging.getLogger(__name__).info("Building video decoder")
        model = self.load(dtype)
        yield from model.decode_video(
            latent.to(self._device, dtype or self._dtype),
            tiling_config,
            generator,
            keyframes=keyframes,
        )

    def decode_owned_single_frames(self, latents, generator=None, *, dtype=None):
        def planes():
            if latents:
                model = self.load(dtype)
                yield from model.decode_single_frames(
                    [z.to(self._device, dtype or self._dtype) for z in latents],
                    generator,
                )

        return OwnedSingleFrames(list(range(len(latents))), planes(), dict)
