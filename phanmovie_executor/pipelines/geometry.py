"""Frame budgets, latent canvases and playback crops shared by the four workflows."""

from dataclasses import dataclass, field, replace
from typing import NamedTuple

import torch

from app.workflows.base import AutoDuration
from phanmovie_executor.models.video_encoder import ScaleFactors

VIDEO_SCALE = ScaleFactors(8, 32, 32)
DEFAULT_AUTO_DURATION = AutoDuration()
DISTILLED_SIGMAS = torch.tensor(
    [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
)
STAGE_2_DISTILLED_SIGMAS = DISTILLED_SIGMAS[-4:]


class VideoPixelShape(NamedTuple):
    batch: int
    frames: int
    height: int
    width: int
    fps: float


class PipelineOutput(NamedTuple):
    video: object
    audio: object
    num_frames: int
    tiling_config: object


@dataclass(frozen=True)
class VideoAudio:
    video: object = None
    audio: object = None

    def __iter__(self):
        return iter((self.video, self.audio))


@dataclass(frozen=True)
class ModalitySpec:
    latent: torch.Tensor
    conditioning_fps: float
    context: torch.Tensor | None = None
    conditionings: list = field(default_factory=list)
    noise_scale: float = 1.0
    frozen: bool = False


def require_num_frames_source(num_frames, duration_predictor):
    if not isinstance(num_frames, int) and duration_predictor is None:
        raise ValueError("Automatic duration requires a duration-head checkpoint")


def resolve_num_frames(
    num_frames, duration_predictor, *, video_encoding, audio_encoding, frame_rate
):
    if isinstance(num_frames, int):
        return num_frames
    require_num_frames_source(num_frames, duration_predictor)
    return duration_predictor(
        video_encoding,
        audio_encoding,
        frame_rate=frame_rate,
        min_seconds=num_frames.min_seconds,
        max_seconds=num_frames.max_seconds,
    )


def snap_frames_to_grid(frames, scale_factors=VIDEO_SCALE):
    if frames < 1:
        raise ValueError("Video duration must include at least one frame")
    return frames - (frames - 1) % scale_factors.time


def assert_resolution(height, width, is_two_stage, *, divisor=None):
    multiple = divisor or (64 if is_two_stage else 32)
    if min(height, width) < multiple or height % multiple or width % multiple:
        raise ValueError(
            f"Video dimensions {width}x{height} must be positive multiples of {multiple}"
        )


def create_initial_video_latent(*, pixel_shape, device, dtype, scale_factors):
    b, t, h, w, _ = pixel_shape
    return torch.zeros(
        b,
        128,
        (t - 1) // scale_factors.time + 1,
        h // scale_factors.height,
        w // scale_factors.width,
        device=device,
        dtype=dtype,
    )


def create_initial_audio_latent(video_latent, *, fps, video_scale_factors):
    frames = 1 + (video_latent.size(2) - 1) * video_scale_factors.time
    return video_latent.new_zeros(video_latent.size(0), 8, round(frames / fps * 25), 16)


def trim_audio_to_video_duration(decoded_audio, *, num_frames, playback_fps):
    end = round(num_frames / playback_fps * decoded_audio.sampling_rate)
    return replace(decoded_audio, waveform=decoded_audio.waveform[..., :end])


def resolve_canvas(frames):
    content = frames - 1
    if content < 1 or content % 8:
        raise ValueError("DFR duration must be at least 9 frames on the 8k+1 grid")
    segment = min((32, 24), key=lambda length: -content % length)
    padded = content + (-content) % segment
    return padded + 1, segment, list(range(segment, padded + 1, segment))


def trim_video_to_requested_frames(
    latent, *, canvas_frames, requested_frames, temporal_upscalings, temporal_scale
):
    frames = 1 + (requested_frames - 1) * 2**temporal_upscalings
    if frames > canvas_frames:
        raise ValueError("Requested video exceeds the generated canvas")
    return latent[:, :, : 1 + (frames - 1) // temporal_scale], frames
