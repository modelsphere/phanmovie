"""Decode each distinct reference still once and encode it at each stage's resolution."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from phanmovie_executor.pipelines.media_inputs import (
    BackgroundStill,
    check_conditioning_still,
    load_conditioning_still,
)
from phanmovie_executor.pipelines.conditioning import LatentReplacement, StillGuide

from phanmovie_executor.models.video_encoder import VideoEncoder


@dataclass(frozen=True)
class ImageBinding:
    frame_idx: int
    mode: str


@dataclass(frozen=True)
class ImageInput:
    path: str
    strength: float
    binding: ImageBinding
    crf: int | None = None


@dataclass(frozen=True)
class LoadedImageConditioning:
    still: object
    binding: ImageBinding
    strength: float

    @property
    def frame_idx(self):
        return self.binding.frame_idx

    def map_frame_index(self, mapper):
        index = mapper(self.frame_idx)
        return (
            None
            if index is None
            else replace(self, binding=replace(self.binding, frame_idx=index))
        )

    def assert_in_clip(self, num_frames):
        if not 0 <= self.frame_idx < num_frames:
            raise ValueError(
                f"Reference frame {self.frame_idx} is outside a {num_frames}-frame clip"
            )

    def to_item(self, encoded):
        if self.binding.mode == "replace":
            return LatentReplacement(encoded, (self.frame_idx + 7) // 8, self.strength)
        return StillGuide(encoded, self.frame_idx, self.strength)


def image_conditionings(*, images, height, width, video_encoder, device, dtype):
    return [
        img.to_item(video_encoder(img.still.tensor(height, width, dtype, device)))
        for img in images
    ]


class ImageConditioner:
    def __init__(self, path, dtype, device, *, encoder=None):
        self.path, self.dtype, self.device = path, dtype, device
        self.encoder = encoder
        self._readers = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="reference-still"
        )

    # LTX 2.5 reference-image training compression.
    default_image_crf = 18

    def resolve_crf(self, images):
        return [
            replace(img, crf=self.default_image_crf) if img.crf is None else img
            for img in images
        ]

    def load_conditionings(self, images, color_space=None):
        loaded = []
        stills = {}
        for img in self.resolve_crf(images):
            key = (img.path, img.crf)
            if key not in stills:
                check_conditioning_still(img.path, color_space)
                future = self._readers.submit(
                    load_conditioning_still, img.path, img.crf, color_space
                )
                stills[key] = BackgroundStill(future)
            loaded.append(
                LoadedImageConditioning(
                    still=stills[key], binding=img.binding, strength=img.strength
                )
            )
        return loaded

    def preload(self):
        if self.encoder is None:
            self.encoder = VideoEncoder.load(self.path, self.dtype, self.device)
        return self

    def __call__(self, fn):
        encoder = self.encoder or VideoEncoder.load(self.path, self.dtype, self.device)
        return fn(encoder)
