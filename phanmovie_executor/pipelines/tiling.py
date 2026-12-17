"""Plan overlapping DiffVAE decode tiles on the final transformer feature grid."""

import json
import math
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import product
from typing import NamedTuple

import torch
from safetensors import safe_open

AUTO_TILING = object()


class Interval(NamedTuple):
    start: int
    end: int
    left_ramp: int
    right_ramp: int


class Axis(NamedTuple):
    intervals: list


@dataclass(frozen=True)
class DimensionSizeConfig:
    tile_size: int = 0
    overlap: int = 0


def _split(length, *, tile, overlap, floor, causal):
    if not tile or length <= tile:
        return Axis([Interval(0, length, 0, 0)])
    if overlap >= tile or floor > tile:
        raise ValueError("Tile must cover its kernel and exceed the overlap")
    stride = tile - overlap
    count = 1 + math.ceil((length - tile) / stride)
    starts = [i * stride for i in range(count)]
    ends = [min(s + tile, length) for s in starts]
    starts[-1] = min(starts[-1], length - floor)
    return Axis(
        [
            Interval(
                s - int(causal and i > 0),
                e,
                ends[i - 1] - s + int(causal) if i else 0,
                e - starts[i + 1] if i + 1 < count else 0,
            )
            for i, (s, e) in enumerate(zip(starts, ends))
        ]
    )


@dataclass(frozen=True)
class TileSizeConfig:
    frames: DimensionSizeConfig = DimensionSizeConfig()
    height: DimensionSizeConfig = DimensionSizeConfig()
    width: DimensionSizeConfig = DimensionSizeConfig()

    def to_splitters(self, scale, min_tile_size=None, *, causal_temporal=True):
        axes = (self.frames, self.height, self.width)
        result = []
        for i, (cfg, factor, lower) in enumerate(
            zip(axes, scale, min_tile_size or (1, 1, 1), strict=True)
        ):
            if min(cfg.tile_size, cfg.overlap) < 0 or (
                cfg.tile_size
                and (
                    cfg.overlap >= cfg.tile_size
                    or cfg.tile_size % factor
                    or cfg.overlap % factor
                )
            ):
                raise ValueError("Tile size and overlap must align to the model grid")
            result.append(
                partial(
                    _split,
                    tile=cfg.tile_size // factor,
                    overlap=cfg.overlap // factor,
                    floor=lower,
                    causal=(i == 0 and causal_temporal),
                )
            )
        return result


def activation_budget_bytes(device):
    if torch.device(device).type != "cuda":
        return 0
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(device)
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    return min(free, max(0, int(fraction * total) - torch.cuda.memory_reserved(device)))


@lru_cache(maxsize=8)
def _decoder_geometry(path):
    with safe_open(str(path), framework="pt") as weights:
        config = json.loads(weights.metadata()["config"])["vae"]["decoder"]
        params = sum(
            math.prod(weights.get_slice(k).get_shape())
            for k in weights.keys()
            if k.startswith("decoder.")
        )
    return config, params


def ensure_tiling_config(
    tiling_config,
    *,
    video_shape,
    vae_checkpoint_path,
    device=None,
    free_bytes=None,
    diffvae_optimization=None,
    keyframes=False,
    vae_dtype=torch.bfloat16,
):
    if tiling_config is not AUTO_TILING:
        return tiling_config
    cfg, params = _decoder_geometry(vae_checkpoint_path)
    sizes = (video_shape.frames, video_shape.height, video_shape.width)
    kernels = cfg["stage_kernels"]
    depths = cfg["stage_depths"]
    strides = [x[0] for x in cfg["upsamples"]]
    last = strides[-1]
    patch = cfg["patch_size"]
    factors = (last[0], last[1] * patch, last[2] * patch)

    def up(x, n):
        return math.ceil(x / n) * n

    candidates = []
    overlap = []
    for i, (pixels, step, factor) in enumerate(
        zip(sizes, (8, 32, 32), factors, strict=True)
    ):
        halo = max(
            depths[-2] * (kernels[-2][i] // 2),
            math.ceil(depths[-1] * (kernels[-1][i] // 2) / last[i]),
        )
        edge = up(halo * factor, step)
        overlap.append(edge)
        floor = max(kernels[-2][i], math.ceil(kernels[-1][i] / last[i]))
        smallest = up(max(2 * step, 2 * edge, floor * factor), step)
        candidates.append(
            [
                (n, 1 + max(0, math.ceil((pixels - n) / (n - edge))))
                for n in range(smallest, max(smallest, up(pixels, step)) + 1, step)
            ]
        )
    item = vae_dtype.itemsize
    latent_t = (sizes[0] - 1) // 8 + 1 + 2 * (kernels[0][0] // 2)
    pre = [math.prod(s[i] for s in strides[:-1]) for i in range(3)]
    features = (
        (1 + (latent_t - 1) * pre[0])
        * (sizes[1] // 32 * pre[1])
        * (sizes[2] // 32 * pre[2])
        * cfg["stage_channels"][-2]
        * item
    )
    memory = (
        activation_budget_bytes(device or "cuda") if free_bytes is None else free_bytes
    )
    budget = memory - max(params * item, 2**29 * item) - 2**29 * item - features
    best = None
    for (t, nt), (h, nh), (w, nw) in product(*candidates):
        emit = (
            min(t, sizes[0])
            if nt == 1
            else min(t, max(t - overlap[0], sizes[0] - (nt - 1) * (t - overlap[0]) + 1))
        )
        output_buffers = (
            sizes[1]
            * sizes[2]
            * (2 * t * 3 * item + emit * max(11 * item, 10 * item + 3) // 2)
        )
        if (
            t * (h // patch) * (w // patch) * cfg["stage_channels"][-1] * item * 5
            + output_buffers
            > budget
        ):
            continue
        volume = t * h * w
        score = (nt * nh * nw * volume, -volume, nt * nh * nw, t, h, w)
        if best is None or score < best:
            best = score
    if best is None:
        raise ValueError(f"Insufficient GPU memory for DiffVAE decode of {sizes}")
    return TileSizeConfig(
        *(
            DimensionSizeConfig(n, edge)
            for n, edge in zip(best[-3:], overlap, strict=True)
        )
    )


def get_video_chunks_number(num_frames, tiling_config):
    if tiling_config is None or not tiling_config.frames.tile_size:
        return 1
    axis = tiling_config.frames
    return 1 + max(
        0,
        math.ceil(
            (num_frames - axis.tile_size) / max(1, axis.tile_size - axis.overlap)
        ),
    )
