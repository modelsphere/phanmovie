"""Mux decoded frames and stereo PCM into an H.264/AAC MP4."""

from fractions import Fraction
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import av
import torch
from torch.nn.functional import avg_pool2d


class PlaybackSegment(NamedTuple):
    video: torch.Tensor
    audio: object = None


def resolve_hdr_color_space(*, images=(), hdr=None):
    if hdr is None and any(
        str(image.path).lower().endswith(".exr") for image in images
    ):
        raise ValueError("EXR images require an explicit HDR source color space")
    return hdr


def vae_dtype_for_hdr(hdr, default):
    return torch.float32 if hdr is not None else default


def _i420(rgb):
    """BT.709 non-constant-luminance transform at the decoder's output precision."""
    kr, kb = 0.2126, 0.0722
    kg = 1 - kr - kb
    matrix = rgb.new_tensor(
        (
            (kr, kg, kb),
            (-kr / (2 - 2 * kb), -kg / (2 - 2 * kb), 0.5),
            (0.5, -kg / (2 - 2 * kr), -kb / (2 - 2 * kr)),
        )
    )
    yuv = (rgb @ matrix.T).movedim(-1, 1)
    y = yuv[:, 0].mul(219).add_(16)
    uv = avg_pool2d(yuv[:, 1:].contiguous(), 2).mul_(224).add_(128)
    return (
        torch.cat((y, uv.reshape(len(rgb), -1, rgb.size(2))), dim=1)
        .clamp_(0, 255)
        .byte()
        .cpu()
        .numpy()
    )


def encode_media_segments(
    segments,
    *,
    fps,
    output_path,
    color_space=None,
    video_chunks_number=None,
    video_marker=None,
    audio_marker=None,
):
    frames = iter(segments)
    first = next(frames, None)
    if first is None:
        raise ValueError("Cannot encode an empty video")
    if color_space is not None:
        raise ValueError("The Phanmovie MP4 writer requires SDR output")
    height, width = first.video.shape[1:3]
    path = Path(output_path)
    path.parent.mkdir(exist_ok=True, parents=True)
    video_rate = Fraction(fps).limit_denominator(1000)
    with NamedTemporaryFile(suffix=".mp4", dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with av.open(str(partial), "w", format="mp4") as out:
            video = out.add_stream(
                "libx264", rate=video_rate, options={"crf": "19", "preset": "veryfast"}
            )
            video.width, video.height = width, height
            video.pix_fmt = "yuv420p"
            video.codec_context.thread_type = "FRAME"
            video.codec_context.colorspace = 1
            video.codec_context.color_range = 1
            audio = None
            if first.audio is not None:
                sample_rate = first.audio.sampling_rate
                audio = out.add_stream("aac", rate=sample_rate)
                audio.layout = "stereo"
                audio.codec_context.time_base = Fraction(1, sample_rate)
            index = played = 0
            for segment in chain((first,), frames):
                pixels, sound = segment.video, segment.audio
                if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (height, width, 3):
                    raise ValueError("Video dimensions changed during streaming")
                for batch in pixels.split(max(1, 8388608 // (height * width))):
                    if video_marker is not None:
                        batch = video_marker.embed(batch)
                    for packed in _i420(batch):
                        picture = av.VideoFrame.from_ndarray(packed, format="yuv420p")
                        picture.pts = index
                        picture.time_base = 1 / video_rate
                        index += 1
                        out.mux(video.encode(picture))
                if sound is not None:
                    if audio is None or sound.sampling_rate != sample_rate:
                        raise ValueError("Audio format changed during streaming")
                    samples = sound.waveform
                    if audio_marker is not None:
                        samples = audio_marker.embed(samples)
                    if samples.ndim != 2 or 2 not in samples.shape:
                        raise ValueError("Expected a stereo PCM waveform")
                    if samples.shape[-1] != 2:
                        samples = samples.T
                    if samples.dtype != torch.int16:
                        samples = (samples.clamp(-1, 1) * 32767).to(torch.int16)
                    frame = av.AudioFrame.from_ndarray(
                        samples.contiguous().view(1, -1).cpu().numpy(),
                        format="s16",
                        layout="stereo",
                    )
                    frame.sample_rate = sample_rate
                    frame.time_base = Fraction(1, sample_rate)
                    frame.pts = played
                    played += frame.samples
                    out.mux(audio.encode(frame))
            out.mux(video.encode())
            if audio is not None:
                out.mux(audio.encode())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def encode_video(video, fps, audio, output_path, video_chunks_number=None, **options):
    batches = (video,) if isinstance(video, torch.Tensor) else video
    encode_media_segments(
        (
            PlaybackSegment(batch, audio if i == 0 else None)
            for i, batch in enumerate(batches)
        ),
        fps=fps,
        output_path=output_path,
        **options,
    )
