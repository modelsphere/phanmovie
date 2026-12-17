"""Read model inputs from local image and audio containers."""

from dataclasses import dataclass
from io import BytesIO
from math import ceil
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageCms, ImageOps
from torch.nn import functional as F

from phanmovie_executor.models.audio import Audio


def decode_image(path):
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            profile = source.info.get("icc_profile")
            if profile:
                try:
                    image = ImageCms.profileToProfile(
                        image,
                        BytesIO(profile),
                        ImageCms.createProfile("sRGB"),
                        outputMode="RGB",
                    )
                except (ValueError, OSError, ImageCms.PyCMSError):
                    pass
            return np.asarray(image.convert("RGB")).copy()
    except (ValueError, OSError) as error:
        raise ValueError(f"Cannot decode image file '{path}'.") from error


def check_conditioning_still(path, color_space):
    if not Path(path).is_file():
        raise ValueError(f"Cannot decode image file '{path}'.")
    if Path(path).suffix.lower() == ".exr" and color_space is None:
        raise ValueError("EXR conditioning requires a source color space")


@dataclass(frozen=True)
class BackgroundStill:
    future: object

    def tensor(self, height, width, dtype, device):
        return self.future.result().tensor(height, width, dtype, device)


@dataclass(frozen=True)
class Still:
    pixels: np.ndarray
    color_space: str | None

    def tensor(self, height, width, dtype, device):
        source = torch.tensor(self.pixels, device=device, dtype=torch.float32)
        h, w = source.shape[:2]
        factor = max(height / h, width / w)
        new_h, new_w = ceil(h * factor), ceil(w * factor)
        scaled = F.interpolate(
            source.permute(2, 0, 1)[None],
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        )
        y, x = (new_h - height) // 2, (new_w - width) // 2
        frame = scaled[:, :, y : y + height, x : x + width].unsqueeze(2)
        if self.color_space is None:
            return (frame / 127.5 - 1).to(dtype)
        if self.color_space != "acescct":
            import colour

            primaries = {
                "srgb_linear": "sRGB",
                "aces2065-1": "ACES2065-1",
                "acescg": "ACEScg",
            }
            matrix = colour.matrix_RGB_to_RGB(
                colour.RGB_COLOURSPACES[primaries[self.color_space]],
                colour.RGB_COLOURSPACES["ACEScg"],
            )
            frame = torch.einsum("ij,bjthw->bithw", frame.new_tensor(matrix), frame)
            frame = torch.where(
                frame <= 0.0078125,
                10.5402377416545 * frame + 0.0729055341958355,
                (torch.log2(frame.clamp_min(0.0078125)) + 9.72) / 17.52,
            )
        return (2 * frame.clamp(0, 1) - 1).to(dtype)


def load_conditioning_still(path, crf, color_space=None):
    check_conditioning_still(path, color_space)
    if Path(path).suffix.lower() == ".exr":
        import OpenImageIO as oiio

        image = oiio.ImageInput.open(str(path))
        if image is None:
            raise ValueError(f"Cannot decode image file '{path}'.")
        try:
            data = image.read_image(format=oiio.FLOAT)
            indices = [image.spec().channelnames.index(c) for c in ("R", "G", "B")]
            return Still(
                data[:, :, indices], getattr(color_space, "value", color_space)
            )
        finally:
            image.close()
    pixels = decode_image(path)
    if crf and min(pixels.shape[:2]) >= 2:
        buffer = BytesIO()
        h, w = (n - n % 2 for n in pixels.shape[:2])
        with av.open(buffer, "w", format="mp4") as writer:
            stream = writer.add_stream(
                "libx264", rate=1, options={"crf": str(crf), "preset": "veryfast"}
            )
            stream.height, stream.width = h, w
            frame = av.VideoFrame.from_ndarray(pixels[:h, :w], format="rgb24").reformat(
                format="yuv420p"
            )
            writer.mux(stream.encode(frame))
            writer.mux(stream.encode())
        buffer.seek(0)
        with av.open(buffer) as reader:
            pixels = next(reader.decode(video=0)).to_ndarray(format="rgb24")
    return Still(pixels, None)


def decode_audio_from_file(path, device, start_time=0.0, max_duration=None):
    with av.open(path) as reader:
        if not reader.streams.audio:
            return None
        stream = reader.streams.audio[0]
        rate = stream.rate
        if start_time:
            reader.seek(int(start_time / stream.time_base), stream=stream)
        parts = []
        for frame in reader.decode(stream):
            if frame.pts is None:
                continue
            start = float(frame.pts * frame.time_base)
            begin = max(0, round((start_time - start) * rate))
            end = (
                frame.samples
                if max_duration is None
                else min(
                    frame.samples, round((start_time + max_duration - start) * rate)
                )
            )
            if end <= 0:
                break
            if end <= begin:
                continue
            data = frame.to_ndarray()
            if not frame.format.is_planar:
                data = data.reshape(-1, len(frame.layout.channels)).T
            if np.issubdtype(data.dtype, np.integer):
                info = np.iinfo(data.dtype)
                shift = 128 if info.min == 0 else 0
                data = (data.astype(np.float32) - shift) / (2 ** (info.bits - 1))
            parts.append(data[:, begin:end])
    if not parts:
        return None
    return Audio(
        torch.from_numpy(np.concatenate(parts, axis=1)).to(device, torch.float32)[None],
        rate,
    )
