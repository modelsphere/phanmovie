"""Diffusion VAE reconstruction of a video volume and its optional keyframe stream."""

import json
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from torch import nn

from .loading import record_load
from .neighborhood import (
    decoder_norm,
    decoder_swiglu,
    neighborhood,
    rgb_readout,
    rotary,
    visible_planes,
)

MAX_ATTENTION_SLAB_BYTES = 1 << 30


class DecoderAttention(nn.Module):
    def __init__(self, width, head_size, kernel):
        super().__init__()
        self.kernel = tuple(kernel)
        self.head_size = head_size
        self.qkv = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.q_norm = nn.RMSNorm(head_size, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_size, eps=1e-6)
        self.proj = nn.Linear(width, width)

    def project(self, streams, times, planes, deterministic, left=0):
        projections = []
        for x, t in zip(streams, times, strict=True):
            q = self.qkv[0](x).unflatten(-1, (-1, self.head_size))
            q = rotary(
                decoder_norm(q, self.q_norm, deterministic) * self.head_size**-0.5,
                t,
                torch.float32,
                left,
            )
            k = self.qkv[1](x).unflatten(-1, (-1, self.head_size))
            k = rotary(
                decoder_norm(k, self.k_norm, deterministic), t, torch.float32, left
            )
            v = self.qkv[2](x).unflatten(-1, (-1, self.head_size))
            projections.append((q, k, v))
        q, k, v = (
            projections[0]
            if len(streams) == 1
            else tuple(
                torch.cat(values, dim=1) for values in zip(*projections, strict=True)
            )
        )
        out = neighborhood(q, k, v, self.kernel, planes).flatten(-2)
        return [self.proj(y) for y in out.split([x.size(1) for x in streams], dim=1)]

    def forward(self, streams, times, planes, deterministic):
        if deterministic:
            return self.project(streams, times, planes, True)
        width = streams[0].size(3)
        radius = self.kernel[2] // 2
        # Q/K/V, rotations and attention outputs all scale with slab volume.
        # Long clips can use several GiB per projection even at quarter width.
        column_bytes = sum(x.numel() // width * x.element_size() for x in streams)
        columns_with_halo = MAX_ATTENTION_SLAB_BYTES // column_bytes
        step = min((width + 3) // 4, max(1, columns_with_halo - 2 * radius))
        result = [torch.empty_like(x) for x in streams]
        for lo in range(0, width, step):
            count = min(step, width - lo)
            left = lo - radius
            cols = torch.arange(left, lo + step + radius, device=streams[0].device)
            # Each width slab has halo pixels, including repeated edge values
            # with independent rotary coordinates beyond the image border.
            cols = cols.clamp(0, width - 1)
            pieces = [x.index_select(3, cols) for x in streams]
            outputs = self.project(pieces, times, planes, False, left)
            for i, dest in enumerate(result):
                dest[:, :, :, lo : lo + count] = outputs[i][:, :, :, radius : radius + count]
            del pieces, outputs
        return result


class DecoderBlock(nn.Module):
    def __init__(self, width, head, kernel, context_width=None):
        super().__init__()
        self.norm1 = nn.RMSNorm(width, eps=1e-6)
        self.norm2 = nn.RMSNorm(width, eps=1e-6)
        self.attn = DecoderAttention(width, head, kernel)
        self.mlp = nn.ModuleDict(
            {
                name: nn.Linear(a, b, bias=False)
                for name, a, b in (
                    ("w_gate", width, 4 * width),
                    ("w_up", width, 4 * width),
                    ("w_down", 4 * width, width),
                )
            }
        )
        if context_width is not None:
            self.context_proj = nn.Linear(context_width, width)
            self.scale_shift_table = nn.Parameter(torch.empty(7, width))

    def forward(self, streams, times, planes, context=(), modulation=None):
        def norm(x, layer, slots):
            y = decoder_norm(x, layer, modulation is None)
            if modulation is not None:
                scale, bias = (
                    modulation[:, i] + self.scale_shift_table[i] for i in slots
                )
                y.mul_(1 + scale[:, None, None, None, :]).add_(bias[:, None, None, None, :])
            return y

        if context:

            def injection(x, ctx):
                if isinstance(ctx, tuple):
                    bands, shape = ctx
                    projected = torch.cat(
                        [self.context_proj(band) for band in bands], dim=3
                    ).reshape(shape)
                else:
                    projected = self.context_proj(ctx)
                # reconstruct owns these noise-state tensors. Reuse them for
                # the residual instead of keeping a second full tile alive.
                return x.add_(projected)

            streams = [
                injection(x, ctx) for x, ctx in zip(streams, context, strict=True)
            ]
        features = [norm(x, self.norm1, (0, 1)) for x in streams]
        residuals = self.attn(features, times, planes, modulation is None)
        del features
        results = []
        for x, attn in zip(streams, residuals, strict=True):
            # The attention output is owned by this block and can also hold
            # the residual while the pointwise MLP runs.
            x = attn.add_(x)
            flat = x.reshape(-1, x.size(-1))
            # A per-row MLP can run in slabs even when the whole video attention is dense.
            y = norm(x, self.norm2, (3, 4)).reshape_as(flat)
            for offset in range(0, len(flat), 32768):
                sl = slice(offset, offset + 32768)
                gated = decoder_swiglu(y[sl], self.mlp.w_gate, self.mlp.w_up)
                flat[sl].add_(self.mlp.w_down(gated))
            results.append(flat.view_as(x))
        return results


class Shuffle(nn.Module):
    def __init__(self, width, stride, reduction):
        super().__init__()
        self.stride = tuple(stride)
        self.proj = nn.Linear(width, width * math.prod(stride) // reduction)

    def forward(self, x, origin, stills=False):
        st, sy, sx = self.stride
        y = rearrange(
            self.proj(x),
            "b t h w (c dt dy dx) -> b (t dt) (h dy) (w dx) c",
            dt=st,
            dy=sy,
            dx=sx,
        )
        if stills:
            return y[:, st - 1 :: st].contiguous()
        return y[:, st - 1 :] if origin else y


class DiffusionDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        widths = config["stage_channels"]
        depths = config["stage_depths"]
        kernels = config["stage_kernels"]
        head = config["head_dim"]
        self.patch_size = config["patch_size"]
        self.conv_in = nn.Linear(config["in_channels"], widths[0])
        self.type_emb = nn.Parameter(torch.empty(config["in_channels"]))
        self.register_buffer("mean", torch.empty(config["in_channels"]))
        self.register_buffer("std", torch.empty_like(self.mean))
        self.det_stages = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for i, (stride, reduction) in enumerate(config["upsamples"]):
            self.det_stages.append(
                nn.ModuleList(
                    DecoderBlock(widths[i], head, kernels[i]) for _ in range(depths[i])
                )
            )
            self.upsamples.append(Shuffle(widths[i], stride, reduction))
        width = config.get("stage5_channels", widths[-1])
        self.diff_blocks = nn.ModuleList(
            DecoderBlock(width, head, config["stage5_kernel"], widths[-1])
            for _ in range(depths[-1])
        )
        time_dim = config.get("t_emb_dim", 384)
        self.time_mlp = nn.Sequential(
            nn.Linear(256, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim)
        )
        self.modulation = nn.Linear(time_dim, 7 * width)
        rgb = config["out_channels"] * self.patch_size**2
        self.conv_in_x_t = nn.Linear(rgb, width)
        self.norm_out = nn.RMSNorm(width, eps=1e-6)
        self.conv_out = nn.Linear(width, rgb)

    @classmethod
    def load(cls, path, dtype, device):
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            vae = json.loads(weights.metadata()["config"])["vae"]
            cfg = vae["decoder"]
            if (
                vae["model_output_type"] != "x0"
                or cfg["default_num_inference_steps"] != 1
            ):
                raise ValueError(
                    "Phanmovie's diffusion decoder requires a single-step x0 checkpoint"
                )
            with torch.device("meta"):
                model = cls(cfg)
            state = {}
            for key in weights.keys():
                if key.startswith("per_channel_statistics."):
                    dest = {"mean-of-means": "mean", "std-of-means": "std"}.get(
                        key.split(".")[-1]
                    )
                    if dest:
                        state[dest] = weights.get_tensor(key).to(device, dtype)
                elif key.startswith("decoder."):
                    name = (
                        key.removeprefix("decoder.")
                        .replace("t_embedder.mlp.", "time_mlp.")
                        .replace("shared_adaln.proj.", "modulation.")
                    )
                    tensor = weights.get_tensor(key).to(device, dtype)
                    if ".qkv." in name:
                        for i, part in enumerate(tensor.chunk(3)):
                            state[name.replace(".qkv.", f".qkv.{i}.")] = part
                    else:
                        state[name] = tensor
        model.load_state_dict(state, strict=True, assign=True)
        record_load("VideoDecoderConfigurator")
        return model.eval()

    def embed(self, latent, stills=False):
        x = latent.movedim(1, -1) * self.std + self.mean
        if stills:
            x = x + self.type_emb
        return self.conv_in(x)

    def time_grid(self, streams, pixel_indices, remaining, origin=0):
        times = [
            torch.arange(
                streams[0].size(1), device=streams[0].device, dtype=torch.float32
            )
        ]
        if len(streams) == 1:
            return times, None
        seconds = (
            torch.where(
                pixel_indices == 0,
                0.0,
                (pixel_indices.float() + (remaining - 1) / 2) / remaining,
            )
            - origin
        )
        times.append(seconds)
        return times, seconds

    def stage(self, i, streams, pixel_indices, origin=True, offset=0):
        stride = math.prod(up.stride[0] for up in self.upsamples[i:])
        times, key_times = self.time_grid(streams, pixel_indices, stride, offset)
        kernel = self.det_stages[i][0].attn.kernel
        planes = (
            visible_planes(len(times[0]), key_times, kernel[0])
            if key_times is not None
            else None
        )
        for block in self.det_stages[i]:
            streams = block(streams, times, planes)
        if i < 3:
            return [self.upsamples[i](x, origin, j != 0) for j, x in enumerate(streams)]
        output = []
        for j, x in enumerate(streams):
            if j:
                batch, planes = x.shape[:2]
                x = x.reshape(batch * planes, 1, *x.shape[2:])
            bands = [
                self.upsamples[i](part, True if j else origin)
                for part in x.chunk(4, dim=3)
            ]
            if j:
                shape = (
                    batch,
                    planes,
                    bands[0].size(2),
                    sum(b.size(3) for b in bands),
                    bands[0].size(4),
                )
                output.append((bands, shape))
            else:
                output.append(torch.cat(bands, dim=3))
        return output

    def reconstruct(self, context, pixel_indices, generator, offset=0):
        reference = context[0]
        p = self.patch_size
        state = []
        for c in context:
            b, t, h, w, _ = c[1] if isinstance(c, tuple) else c.shape
            noise = torch.randn(
                (b, self.config["out_channels"], t, h * p, w * p),
                dtype=reference.dtype,
                device=generator.device if generator else reference.device,
                generator=generator,
            ).to(reference.device)
            packed = rearrange(
                noise, "b c t (h a) (w u) -> b t h w (c u a)", a=p, u=p
            ).contiguous()
            state.append(self.conv_in_x_t(packed))
            del packed, noise
        times, key_times = self.time_grid(state, pixel_indices, 1, offset)
        planes = (
            visible_planes(len(times[0]), key_times, self.config["stage5_kernel"][0])
            if key_times is not None
            else None
        )
        freq = (
            -math.log(10000)
            * torch.arange(128, dtype=torch.float32, device=reference.device)
            / 128
        ).exp()
        theta = self.config["timestep_scale_multiplier"] * freq
        embedding = (
            torch.cat((theta.cos(), theta.sin()))
            .to(reference)
            .expand(reference.size(0), -1)
        )
        mod = self.modulation(F.silu(self.time_mlp(embedding))).unflatten(-1, (7, -1))
        for block in self.diff_blocks:
            state = block(state, times, planes, context, mod)
        pixels = rgb_readout(state[0], self.norm_out, self.conv_out)
        return rearrange(pixels, "b t h w (c dx dy) -> b c t (h dy) (w dx)", dx=p, dy=p)

    def _tiles(self, grid, tiling):
        from .video_encoder import ScaleFactors

        last = self.upsamples[-1].stride
        scale = ScaleFactors(
            last[0], last[1] * self.patch_size, last[2] * self.patch_size
        )
        kernels = self.config["stage_kernels"][-2:]
        floor = tuple(
            max(k4, math.ceil(k5 / s)) for k4, k5, s in zip(*kernels, last, strict=True)
        )
        splits = (
            tiling.to_splitters(scale, min_tile_size=floor, causal_temporal=False)
            if tiling
            else (None,) * 3
        )
        axes = []
        for axis, (size, split, mult) in enumerate(
            zip(grid, splits, scale, strict=True)
        ):
            spans = (
                (
                    (iv.start, iv.end, iv.left_ramp, iv.right_ramp)
                    for iv in split(size).intervals
                )
                if split
                else [(0, size, 0, 0)]
            )
            chunks = []
            for lo, hi, left, right in spans:
                start, stop = lo * mult, hi * mult
                if axis == 0:
                    start, stop = max(0, start - (mult - 1)), stop - (mult - 1)
                ramp = torch.ones(stop - start)
                nl, nr = min(len(ramp), left * mult), min(len(ramp), right * mult)
                if nl:
                    ramp[:nl] *= torch.linspace(0, 1, nl + 2)[1:-1]
                if nr:
                    ramp[-nr:] *= torch.linspace(1, 0, nr + 2)[1:-1]
                chunks.append((slice(lo, hi), slice(start, stop), ramp))
            axes.append(chunks)
        return axes

    @staticmethod
    def _planes(indices, lo, hi):
        keep = (indices >= lo) & (indices < hi)
        for outside, limit in ((indices < lo, lo), (indices >= hi, hi - 1)):
            if outside.any():
                keep[
                    (indices - limit)
                    .abs()
                    .masked_fill(~outside, torch.iinfo(indices.dtype).max)
                    .argmin()
                ] = True
        return keep

    def decode_video(
        self, latent, tiling_config=None, generator=None, *, keyframes=None
    ):
        from itertools import product

        if latent.size(0) != 1:
            raise ValueError("Video output requires one clip at a time")
        first = self.config["stage_kernels"][0]
        strides = tuple(
            math.prod(u.stride[i] for u in self.upsamples) for i in range(3)
        )
        content_t, h, w = latent.shape[-3:]
        padding = [max(0, k - n) for k, n in zip(first, (content_t, h, w), strict=True)]
        pt, py, px = padding
        ghost = 2 * (first[0] // 2)
        pad = (px // 2, px - px // 2, py // 2, py - py // 2, 0, pt + ghost)
        streams = [self.embed(F.pad(latent, pad, mode="replicate"))]
        indices = None
        total = 1 + (content_t - 1) * strides[0]
        if keyframes is not None:
            keyframes.validate(num_frames=total)
            if keyframes.latents.shape[-2:] != (h, w):
                raise ValueError("Keyframe and video latent dimensions differ")
            indices = keyframes.pixel_frame_indices.to(latent.device)
            streams.append(
                self.embed(
                    F.pad(
                        keyframes.latents.to(latent), (*pad[:4], 0, 0), mode="replicate"
                    ),
                    True,
                )
            )
        for i in range(3):
            streams = self.stage(i, streams, indices)
        last = self.upsamples[-1].stride
        grid_t = 1 + (content_t + pt - 1) * strides[0] // last[0]
        axes = self._tiles((grid_t, *streams[0].shape[2:4]), tiling_config)
        y_scale, x_scale = strides[1] * self.patch_size, strides[2] * self.patch_size
        crop_h = slice(py // 2 * y_scale, (py // 2 + h) * y_scale)
        crop_w = slice(px // 2 * x_scale, (px // 2 + w) * x_scale)
        H, W = (h + py) * y_scale, (w + px) * x_scale
        blend_dtype = torch.float16 if latent.dtype == torch.bfloat16 else latent.dtype
        normalize = False
        for axis in axes:
            coverage = torch.zeros(axis[-1][1].stop)
            for _, region, ramp in axis:
                coverage[region] += ramp
            if not torch.allclose(
                coverage, torch.ones_like(coverage), rtol=0, atol=1e-5
            ):
                normalize = True
                break

        def rgb(pixels, start):
            count = max(0, min(pixels.size(2), total - start))
            return (
                pixels[0, :, :count, crop_h, crop_w]
                .permute(1, 2, 3, 0)
                .to(latent.dtype)
                .contiguous()
                .add_(1)
                .mul_(0.5)
                .clamp_(0, 1)
            )

        tail = None
        for j, (time, frames, mt) in enumerate(axes[0]):
            start, end = frames.start, frames.stop
            accumulation = torch.zeros(
                (1, 3, end - start, H, W), device=latent.device, dtype=blend_dtype
            )
            weights = torch.zeros_like(accumulation[:, :1]) if normalize else None
            at_end = time.stop == grid_t
            for (y, rows, my), (x, cols, mx) in product(axes[1], axes[2]):
                part = [streams[0][:, time.start : None if at_end else time.stop, y, x]]
                tile_indices = None
                if indices is not None:
                    keep = self._planes(indices, start, end)
                    # Crop both modalities with matching spatial strides. RMS
                    # normalization selects a different BF16 kernel for packed tiles.
                    selected = streams[1].index_select(1, keep.nonzero().flatten())
                    part.append(selected[:, :, y, x])
                    tile_indices = indices[keep]
                part = self.stage(3, part, tile_indices, time.start == 0, time.start)
                if at_end:
                    part[0] = part[0][
                        :, : max(end - start, self.config["stage5_kernel"][0])
                    ]
                pixels = self.reconstruct(part, tile_indices, generator, start)[
                    :, :, : end - start
                ].to(blend_dtype)
                t_weight = mt[:, None, None].to(latent.device)
                y_weight = my[None, :, None].to(latent.device)
                x_weight = mx[None, None, :].to(latent.device)
                accumulation[:, :, :, rows, cols].add_(
                    pixels * t_weight * y_weight * x_weight
                )
                if weights is not None:
                    weights[:, :, :, rows, cols].add_(t_weight * y_weight * x_weight)
            if tail is not None:
                other, mask = tail
                n = other.size(2)
                accumulation[:, :, :n] += other
                if weights is not None:
                    weights[:, :, :n] += mask
            next_start = axes[0][j + 1][1].start if j + 1 < len(axes[0]) else end
            cut = next_start - start
            tail = (
                (
                    accumulation[:, :, cut:].clone(),
                    weights[:, :, cut:].clone() if normalize else None,
                )
                if cut < end - start
                else None
            )
            if start < total and cut:
                output = accumulation[:, :, :cut]
                if weights is not None:
                    output = output / weights[:, :, :cut].clamp_min(
                        torch.finfo(blend_dtype).tiny
                    )
                yield rgb(output, start)

    def decode_single_frames(self, latents, generator=None):
        for i, latent in enumerate(latents):
            source = generator[i] if isinstance(generator, (tuple, list)) else generator
            yield torch.cat(list(self.decode_video(latent, generator=source)))
