"""Classifier-free, spatiotemporal and cross-modal guidance for joint flow sampling."""

from dataclasses import dataclass, field, fields, replace

import torch

from .geometry import VideoAudio


@dataclass(frozen=True)
class TokenTimes:
    values: torch.Tensor
    indices: torch.Tensor
    zero_index: int | None

    def per_token(self):
        return self.values.gather(1, self.indices.long()).unsqueeze(-1)


@dataclass(frozen=True)
class Modality:
    latent: torch.Tensor
    positions: torch.Tensor
    sigma: torch.Tensor
    timesteps: TokenTimes
    context: torch.Tensor
    enabled: bool = True
    attention_mask: torch.Tensor | None = None
    keyframes_mask: torch.Tensor | None = None
    context_mask: torch.Tensor | None = None

    def split(self, sizes):
        ret = []
        for lo, count in zip([0, *torch.tensor(sizes).cumsum(0).tolist()], sizes):
            end = lo + count
            parts = {
                f.name: v[lo:end]
                for f in fields(self)
                if isinstance(v := getattr(self, f.name), torch.Tensor)
            }
            ret.append(
                replace(
                    self,
                    **parts,
                    timesteps=TokenTimes(
                        self.timesteps.values[lo:end],
                        self.timesteps.indices[lo:end],
                        self.timesteps.zero_index,
                    ),
                )
            )
        return ret


def _stream(state, contexts, sigma, enabled=True):
    if state is None:
        return None
    if any(c is None for c in contexts):
        raise ValueError("Positive context required for each active modality")

    def batch(x):
        return (
            torch.cat([x] * len(contexts)) if x is not None and len(contexts) > 1 else x
        )

    mask = state.denoise_mask
    indices = torch.searchsorted(
        mask.values, mask.tensor.reshape(state.latent.size(0), -1), out_int32=True
    )
    sig = sigma.expand(state.latent.size(0) * len(contexts))
    if state.frozen:
        sig = torch.zeros_like(sig)
    times = TokenTimes(
        mask.values[None] * sig[:, None], batch(indices), mask.zero_index
    )
    return Modality(
        batch(state.latent),
        batch(state.positions),
        sig,
        times,
        torch.cat(contexts),
        enabled,
        batch(state.attention_mask),
        batch(state.keyframes_mask),
    )


@dataclass(frozen=True)
class Estimate:
    denoised: torch.Tensor
    uncond: object = None
    cond: object = None
    ptb: object = None
    mod: object = None


class SimpleDenoiser:
    def __call__(
        self,
        transformer,
        video_state,
        audio_state,
        sigmas,
        step_index,
        v_context=None,
        a_context=None,
    ):
        sigma = sigmas[step_index]
        results = transformer(
            video=_stream(video_state, [v_context], sigma),
            audio=_stream(audio_state, [a_context], sigma),
            perturbations=None,
        )
        return VideoAudio(*(Estimate(x) if x is not None else None for x in results))


@dataclass(frozen=True)
class MultiModalGuiderParams:
    cfg_scale: float = 1.0
    stg_scale: float = 0.0
    stg_blocks: tuple | list | None = field(default_factory=tuple)
    rescale_scale: float = 0.0
    modality_scale: float = 1.0
    skip_step: int = 0


@dataclass(frozen=True)
class MultiModalGuider:
    params: MultiModalGuiderParams
    negative_context: torch.Tensor | None = None


class AttentionSkips:
    """Keep skipped attention blocks on the host, create batch masks only for mixed passes."""

    def __init__(self, plans, device, dtype):
        self.plans, self.device, self.dtype = plans, device, dtype

    def batch_slice(self, start, end):
        return AttentionSkips(self.plans[start:end], self.device, self.dtype)

    def _skip(self, kind, block):
        return [
            kind in plan and (plan[kind] is None or block in plan[kind])
            for plan in self.plans
        ]

    def all_in_batch(self, kind, block):
        return all(self._skip(kind, block))

    def any_in_batch(self, kind, block):
        return any(self._skip(kind, block))

    def mask(self, kind, block):
        return torch.tensor(
            [not flag for flag in self._skip(kind, block)],
            device=self.device,
            dtype=self.dtype,
        )[:, None, None]


def _combine(params, cond, negative, perturbed, isolated, mask):
    c = cond.float()

    def difference(scale, other):
        return scale * (c - (other.float() if isinstance(other, torch.Tensor) else 0.0))

    pred = (
        c
        + difference(params.cfg_scale - 1, negative)
        + difference(params.stg_scale, perturbed)
        + difference(params.modality_scale - 1, isolated)
    )
    if params.rescale_scale:
        active = (mask != 0).expand_as(c)
        n = active.sum()

        def std(x):
            mean = torch.where(active, x, 0.0).sum() / n
            return (
                torch.where(active, x, mean).std() * ((x.numel() - 1) / (n - 1)).sqrt()
            )

        ratio = torch.where(n > 1, std(c) / std(pred), 1.0)
        pred = pred * (params.rescale_scale * ratio + (1 - params.rescale_scale))
    return pred.to(cond.dtype)


class GuidedDenoiser:
    def __init__(self, video_guider=None, audio_guider=None):
        default = MultiModalGuider(MultiModalGuiderParams())
        self.video_guider = video_guider or default
        self.audio_guider = audio_guider or default
        self.last = [None, None]

    def __call__(
        self,
        transformer,
        video_state,
        audio_state,
        sigmas,
        step_index,
        v_context=None,
        a_context=None,
    ):
        states = (video_state, audio_state)
        contexts = (v_context, a_context)
        guides = (self.video_guider, self.audio_guider)
        skip = [
            bool(g.params.skip_step and step_index % (1 + g.params.skip_step))
            for g in guides
        ]
        if all(skip):
            return VideoAudio(*self.last)
        passes = {"cond": (contexts, {})}
        if any(g.params.cfg_scale != 1.0 for g in guides):
            neg = tuple(
                g.negative_context if g.negative_context is not None else c
                for g, c in zip(guides, contexts, strict=True)
            )
            passes["uncond"] = (neg, {})
        blocked = {
            i: g.params.stg_blocks for i, g in enumerate(guides) if g.params.stg_scale
        }
        if blocked:
            passes["ptb"] = (contexts, blocked)
        if any(g.params.modality_scale != 1.0 for g in guides):
            passes["mod"] = (contexts, {2: None, 3: None})
        inputs = [
            _stream(
                state,
                [c[i] for c, _ in passes.values()],
                sigmas[step_index],
                not skip[i],
            )
            for i, state in enumerate(states)
        ]
        x = next(s for s in states if s is not None).latent
        ptb = AttentionSkips(
            [plan for _, plan in passes.values() for _ in range(x.size(0))],
            x.device,
            x.dtype,
        )
        outputs = transformer(video=inputs[0], audio=inputs[1], perturbations=ptb)
        for i, predictions in enumerate(outputs):
            if predictions is None or skip[i]:
                continue
            result = dict(zip(passes, predictions.chunk(len(passes)), strict=True))
            pred = _combine(
                guides[i].params,
                result["cond"],
                result.get("uncond"),
                result.get("ptb"),
                result.get("mod"),
                states[i].denoise_mask.tensor,
            )
            self.last[i] = Estimate(denoised=pred, **result)
        return VideoAudio(*self.last)
