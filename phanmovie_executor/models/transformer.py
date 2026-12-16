"""Joint video/audio flow transformer for the Dev and distilled 22B checkpoints."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


@lru_cache(maxsize=32)
def _bands(size, axes, theta, device):
    rates = np.power(theta, np.linspace(0.0, 1.0, size // (2 * axes))) * (math.pi / 2)
    return torch.as_tensor(rates, dtype=torch.float32, device=device)


def rotary_grid(bounds, size, heads, limits, dtype, theta):
    coords = bounds.mean(-1) if bounds.ndim == 4 else bounds
    coords = torch.stack(
        [coords[:, i] / limit for i, limit in enumerate(limits)], dim=-1
    )
    bands = _bands(size, len(limits), theta, coords.device)
    angles = ((coords * 2 - 1).unsqueeze(-2) * bands[:, None]).flatten(-2)
    extra = size // 2 - angles.size(-1)
    cs, sn = F.pad(angles.cos(), (extra, 0), value=1), F.pad(angles.sin(), (extra, 0))
    return tuple(
        x.unflatten(-1, (heads, -1)).transpose(1, 2).to(dtype) for x in (cs, sn)
    )


def _rotate(x, grid):
    if grid is None:
        return x
    cs, sn = grid
    a, b = x.chunk(2, -1)
    return torch.cat(((a * cs).addcmul(-sn, b), (b * cs).addcmul(sn, a)), dim=-1)


class Attention(nn.Module):
    def __init__(self, width, context_width, heads, head_width):
        super().__init__()
        inner = heads * head_width
        self.heads = heads
        self.to_q = nn.Linear(width, inner)
        self.to_k = nn.Linear(context_width, inner)
        self.to_v = nn.Linear(context_width, inner)
        self.q_norm = nn.RMSNorm(inner, eps=1e-6)
        self.k_norm = nn.RMSNorm(inner, eps=1e-6)
        self.to_gate_logits = nn.Linear(width, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, width))

    def forward(
        self, x, context, q_grid=None, k_grid=None, mask=None, skip=False, keep=None
    ):
        def heads(y):
            return y.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        v = self.to_v(context)
        if skip:
            return self.to_out(v)
        q = _rotate(heads(self.q_norm(self.to_q(x))), q_grid)
        k = _rotate(heads(self.k_norm(self.to_k(context))), k_grid)
        priority = [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        with sdpa_kernel(priority, set_priority=True):
            attn = F.scaled_dot_product_attention(q, k, heads(v), attn_mask=mask)
        y = (
            attn.transpose(1, 2) * (2 * self.to_gate_logits(x).sigmoid()).unsqueeze(-1)
        ).flatten(2)
        if keep is not None:
            y = y * keep + v * (1 - keep)
        return self.to_out(y)


class GELUProjection(nn.Module):
    def __init__(self, width, bias):
        super().__init__()
        self.proj = nn.Linear(width, 4 * width, bias=bias)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, width, bias):
        super().__init__()
        self.net = nn.Sequential(
            GELUProjection(width, bias),
            nn.Identity(),
            nn.Linear(4 * width, width, bias=bias),
        )

    def forward(self, x):
        return self.net(x)


class TimeEmbedding(nn.Module):
    def __init__(self, width, count):
        super().__init__()
        mlp = nn.Sequential()
        mlp.add_module("linear_1", nn.Linear(256, width))
        mlp.add_module("activation", nn.SiLU())
        mlp.add_module("linear_2", nn.Linear(width, width))
        self.emb = nn.ModuleDict({"timestep_embedder": mlp})
        self.linear = nn.Linear(width, width * count)

    def forward(self, time, batch, dtype):
        freq = (
            -math.log(10000)
            * torch.arange(128, device=time.device, dtype=torch.float32)
            / 128
        ).exp()
        angles = time.flatten()[:, None].float() * freq
        phase = torch.cat((angles.cos(), angles.sin()), dim=-1)
        embedded = self.emb["timestep_embedder"](phase.to(dtype))
        values = self.linear(F.silu(embedded))
        return values.reshape(batch, -1, values.size(-1)), embedded.reshape(
            batch, -1, embedded.size(-1)
        )


@dataclass
class Stream:
    x: torch.Tensor
    context: torch.Tensor
    time: torch.Tensor
    embedding: torch.Tensor
    index: torch.Tensor | None
    prompt: torch.Tensor
    grid: tuple
    context_mask: torch.Tensor | None
    mask: torch.Tensor | None
    enabled: bool
    cross_grid: tuple | None = None
    cross_time: torch.Tensor | None = None
    cross_gate: torch.Tensor | None = None

    def per_token(self, tensor):
        if self.index is None:
            return tensor
        return tensor.flatten(0, 1)[self.index]

    def modulation(self, table, first, stop, values):
        flat = values.unflatten(-1, tuple(table.shape))[:, :, first:stop]
        return (self.per_token(flat) + table[first:stop].to(values)).unbind(2)


class JointBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        for p in ("", "audio_"):
            width = config[p + "num_attention_heads"] * config[p + "attention_head_dim"]
            heads, head_width = (
                config[p + "num_attention_heads"],
                config[p + "attention_head_dim"],
            )
            self.add_module(p + "attn1", Attention(width, width, heads, head_width))
            self.add_module(
                p + "attn2",
                Attention(width, config[p + "cross_attention_dim"], heads, head_width),
            )
            self.add_module(
                p + "ff", FeedForward(width, config.get(p + "ff_bias", True))
            )
            self.register_parameter(
                p + "scale_shift_table", nn.Parameter(torch.empty(9, width))
            )
            self.register_parameter(
                p + "prompt_scale_shift_table", nn.Parameter(torch.empty(2, width))
            )
        video = self.scale_shift_table.size(-1)
        audio = self.audio_scale_shift_table.size(-1)
        heads, head_width = (
            config["audio_num_attention_heads"],
            config["audio_attention_head_dim"],
        )
        self.audio_to_video_attn = Attention(video, audio, heads, head_width)
        self.video_to_audio_attn = Attention(audio, video, heads, head_width)
        self.scale_shift_table_a2v_ca_video = nn.Parameter(torch.empty(5, video))
        self.scale_shift_table_a2v_ca_audio = nn.Parameter(torch.empty(5, audio))

    @staticmethod
    def _self_and_text(s, self_attn, text_attn, table, prompt_table, skip, keep):
        if s is None or not s.enabled:
            return
        shift, scale, gate = s.modulation(table, 0, 3, s.time)
        h = _norm(s.x) * (1 + scale) + shift
        s.x = s.x + self_attn(h, h, s.grid, s.grid, s.mask, skip, keep) * gate
        shift, scale, gate = s.modulation(table, 6, 9, s.time)
        h = _norm(s.x) * (1 + scale) + shift
        shift_k, scale_k = (
            prompt_table.to(s.prompt)
            + s.prompt.unflatten(-1, tuple(prompt_table.shape))
        ).unbind(2)
        ctx = s.context * (1 + scale_k) + shift_k
        s.x = s.x + text_attn(h, ctx, mask=s.context_mask) * gate

    @staticmethod
    def _cross(source, snapshot, table, direction):
        scale, shift = source.modulation(
            table[:4], direction, direction + 2, source.cross_time
        )
        return _norm(snapshot) * (1 + scale) + shift

    def _exchange(
        self, dst, src, x, y, table, other_table, attention, direction, flags
    ):
        skip, keep = flags
        if not dst.enabled or skip:
            return x
        query = self._cross(dst, x, table, direction)
        context = self._cross(src, y, other_table, direction)
        gate = table[4].to(dst.cross_gate) + dst.cross_gate
        update = attention(query, context, dst.cross_grid, src.cross_grid) * gate
        if keep is not None:
            update = update * keep
        return x + update

    @staticmethod
    def _ff(s, table, ff):
        if s is not None and s.enabled:
            shift, scale, gate = s.modulation(table, 3, 6, s.time)
            s.x = s.x + ff(_norm(s.x) * (1 + scale) + shift) * gate

    def forward(self, v, a, flags):
        self._self_and_text(
            v,
            self.attn1,
            self.attn2,
            self.scale_shift_table,
            self.prompt_scale_shift_table,
            *flags[0],
        )
        self._self_and_text(
            a,
            self.audio_attn1,
            self.audio_attn2,
            self.audio_scale_shift_table,
            self.audio_prompt_scale_shift_table,
            *flags[1],
        )
        if v is not None and a is not None:
            vx, ax = v.x, a.x
            vt, at = (
                self.scale_shift_table_a2v_ca_video,
                self.scale_shift_table_a2v_ca_audio,
            )
            v.x = self._exchange(
                v, a, vx, ax, vt, at, self.audio_to_video_attn, 0, flags[2]
            )
            a.x = self._exchange(
                a, v, ax, vx, at, vt, self.video_to_audio_attn, 2, flags[3]
            )
        self._ff(v, self.scale_shift_table, self.ff)
        self._ff(a, self.audio_scale_shift_table, self.audio_ff)


class AVTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.stream_blocks = False
        self.num_blocks = config["num_layers"]
        for p in ("", "audio_"):
            width = config[p + "num_attention_heads"] * config[p + "attention_head_dim"]
            self.add_module(
                p + "patchify_proj",
                nn.Linear(config.get(p + "in_channels", 128), width),
            )
            self.add_module(
                p + "proj_out", nn.Linear(width, config[p + "out_channels"])
            )
            self.add_module(p + "adaln_single", TimeEmbedding(width, 9))
            self.add_module(p + "prompt_adaln_single", TimeEmbedding(width, 2))
            self.register_parameter(
                p + "scale_shift_table", nn.Parameter(torch.empty(2, width))
            )
        v, a = self.scale_shift_table.size(-1), self.audio_scale_shift_table.size(-1)
        self.keyframes_abs_pos_embedding = nn.Parameter(torch.empty(1, v))
        self.av_ca_a2v_gate_adaln_single = TimeEmbedding(v, 1)
        self.av_ca_v2a_gate_adaln_single = TimeEmbedding(a, 1)
        self.av_ca_video_scale_shift_adaln_single = TimeEmbedding(v, 4)
        self.av_ca_audio_scale_shift_adaln_single = TimeEmbedding(a, 4)
        self.transformer_blocks = nn.ModuleList(
            JointBlock(config) for _ in range(self.num_blocks)
        )

    @classmethod
    def from_metadata(cls, metadata):
        return cls(metadata["config"]["transformer"])

    def _prepare(self, m, other, p):
        if m is None:
            return None
        config = self.config
        x = getattr(self, p + "patchify_proj")(m.latent)
        b, _, width = x.shape
        if p == "" and m.keyframes_mask is not None:
            x = x + (m.keyframes_mask > 0).to(
                x.dtype
            ) * self.keyframes_abs_pos_embedding.to(x)
        heads = config[p + "num_attention_heads"]
        mult = config["timestep_scale_multiplier"]
        times = m.timesteps.values * mult
        mod, embedding = getattr(self, p + "adaln_single")(times, b, x.dtype)
        prompt, _ = getattr(self, p + "prompt_adaln_single")(m.sigma * mult, b, x.dtype)
        index = m.timesteps.indices
        if index is not None:
            index = index + torch.arange(b, device=x.device, dtype=torch.int32)[
                :, None
            ] * mod.size(1)
        theta = config["positional_embedding_theta"]
        bounds = m.positions
        grid = rotary_grid(
            bounds,
            width,
            heads,
            config[p + "positional_embedding_max_pos"],
            x.dtype,
            theta,
        )
        mask = m.context_mask
        if mask is not None and not mask.is_floating_point():
            mask = (mask - 1).to(x.dtype).reshape(
                b, 1, -1, mask.size(-1)
            ) * torch.finfo(x.dtype).max
        sm = m.attention_mask
        if sm is not None:
            info = torch.finfo(x.dtype)
            sm = torch.where(
                sm > 0, sm.clamp_min(info.tiny).log().to(x.dtype), info.min
            ).unsqueeze(1)
        s = Stream(
            x,
            m.context.reshape(b, -1, width),
            mod,
            embedding,
            index,
            prompt,
            grid,
            mask,
            sm,
            m.enabled,
        )
        if other is not None:
            limits = [
                max(
                    config["positional_embedding_max_pos"][0],
                    config["audio_positional_embedding_max_pos"][0],
                )
            ]
            s.cross_grid = rotary_grid(
                bounds[:, :1],
                config["audio_cross_attention_dim"],
                heads,
                limits,
                x.dtype,
                theta,
            )
            gate = (
                self.av_ca_v2a_gate_adaln_single
                if p
                else self.av_ca_a2v_gate_adaln_single
            )
            shifts = (
                self.av_ca_audio_scale_shift_adaln_single
                if p
                else self.av_ca_video_scale_shift_adaln_single
            )
            s.cross_time, _ = shifts(times, b, x.dtype)
            s.cross_gate, _ = gate(
                other.sigma * config["av_ca_timestep_scale_multiplier"], b, x.dtype
            )
        return s

    @staticmethod
    def _prediction(s, table, readout):
        if s is None:
            return None
        shift, scale = (table.to(s.x) + s.per_token(s.embedding).unsqueeze(2)).unbind(2)
        return readout(
            F.layer_norm(s.x, (s.x.size(-1),), eps=1e-6) * (1 + scale) + shift
        )

    def forward(self, video, audio, perturbations=None):
        v = self._prepare(video, audio, "")
        a = self._prepare(audio, video, "audio_")
        for i, block in enumerate(self.transformer_blocks):
            flags = []
            for slot in range(4):
                skip = perturbations is not None and perturbations.all_in_batch(slot, i)
                partial = (
                    not skip
                    and perturbations is not None
                    and perturbations.any_in_batch(slot, i)
                )
                flags.append((skip, perturbations.mask(slot, i) if partial else None))
            if self.stream_blocks:
                device = (v if v is not None else a).x.device
                weights = {
                    name: param.to(device, non_blocking=True)
                    for name, param in block.named_parameters()
                }
                torch.func.functional_call(block, weights, (v, a, flags), strict=True)
                del weights
            else:
                block(v, a, flags)
        return self._prediction(
            v, self.scale_shift_table, self.proj_out
        ), self._prediction(a, self.audio_scale_shift_table, self.audio_proj_out)


class FlowPrediction(nn.Module):
    """Convert the two velocity fields to clean latent estimates at each token's time."""

    def __init__(self, velocity_model):
        super().__init__()
        self.velocity_model = velocity_model

    @property
    def num_blocks(self):
        return self.velocity_model.num_blocks

    @classmethod
    def load(cls, weights, config, device, offload="none"):
        from .loading import record_load

        with torch.device("meta"):
            model = AVTransformer(config)
        # Scale/shift tables are stored as float32, the matmul weights as BF16.
        # Keep both in their trained precision when assigning from safetensors.
        model.stream_blocks = offload != "none" and torch.device(device).type == "cuda"
        state = {}
        for name in model.state_dict():
            tensor = weights.get_tensor("model.diffusion_model." + name)
            if model.stream_blocks and name.startswith("transformer_blocks."):
                # Disk mode retains the file-backed mapping. CPU mode keeps
                # pinned host weights for repeated nonblocking transfers.
                state[name] = tensor.pin_memory() if offload == "cpu" else tensor
            else:
                state[name] = tensor.to(device)
        model.load_state_dict(state, assign=True, strict=True)
        record_load("LTXModelConfigurator")
        return cls(model.eval())

    def forward(self, video, audio, perturbations=None):
        velocities = self.velocity_model(video, audio, perturbations)
        estimates = []
        for stream, velocity in zip((video, audio), velocities, strict=True):
            if velocity is None:
                estimates.append(None)
            else:
                time = stream.timesteps.per_token().float()
                estimates.append(
                    (stream.latent.float() - velocity.float() * time).to(
                        stream.latent.dtype
                    )
                )
        return tuple(estimates)
