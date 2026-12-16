"""MSR / AVref LoRA introspection.

The MSR checkpoints are ordinary LTX-2.5 LoRAs with one extra thing: a pair of
learned *slot embedding* MLPs (Fourier features -> 2-layer MLP) that tell the
model which reference slot a token came from. The slot MLP is loaded separately
from the transformer's LoRA factors.

Layout mirror of ``ComfyUI-LTX2.5-MSR`` (``nodes.py``):

* image slot state under ``reference_slot_embedding.*``
  (optionally ``diffusion_model.``-prefixed)
* audio slot state under ``reference_audio_slot_embedding.*``

Both are ``{frequencies, net.0.weight, net.0.bias, net.2.weight, net.2.bias}``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

IMAGE_SLOT_PREFIXES = (
    "diffusion_model.reference_slot_embedding.",
    "reference_slot_embedding.",
)
AUDIO_SLOT_PREFIXES = (
    "diffusion_model.reference_audio_slot_embedding.",
    "reference_audio_slot_embedding.",
)

#: Audio reference layout this backend implements. The absolute-window scheme is
#: what ``ComfyUI-LTX2.5-MSR`` v1.2.x implements for AVref checkpoints: each
#: connected clip occupies its own window on the image-slot timeline, and missing
#: clips leave their window empty instead of shifting later ones.
SUPPORTED_AUDIO_LAYOUT = "absolute_image_slot_windows"

_REQUIRED_TENSORS = (
    "frequencies",
    "net.0.weight",
    "net.0.bias",
    "net.2.weight",
    "net.2.bias",
)

#: Slot ids are normalised by this constant before the Fourier features are
#: computed. Matches the training code and the ComfyUI node.
_SLOT_SCALE = 16.0


class MSRLoraError(ValueError):
    """The supplied LoRA is missing something the MSR guide needs."""


@dataclass(frozen=True)
class SlotEmbedding:
    """Fourier-feature MLP producing the per-slot additive latent embedding."""

    frequencies: torch.Tensor  # (n_freq,)
    weight0: torch.Tensor      # (hidden, 1 + 2*n_freq)
    bias0: torch.Tensor        # (hidden,)
    weight2: torch.Tensor      # (dim, hidden)
    bias2: torch.Tensor        # (dim,)

    @property
    def dim(self) -> int:
        return int(self.bias2.numel())

    def __call__(self, slot_id: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return a ``(dim,)`` embedding for ``slot_id`` (1-based)."""
        freqs = self.frequencies.to(device=device, dtype=torch.float32)
        scaled = torch.tensor(float(slot_id), device=device, dtype=torch.float32) / _SLOT_SCALE
        phases = scaled * freqs
        features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases)))

        w0 = self.weight0.to(device=device, dtype=torch.float32)
        b0 = self.bias0.to(device=device, dtype=torch.float32)
        hidden = torch.nn.functional.silu(torch.nn.functional.linear(features, w0, b0))
        w2 = self.weight2.to(device=device, dtype=torch.float32)
        b2 = self.bias2.to(device=device, dtype=torch.float32)
        return torch.nn.functional.linear(hidden, w2, b2).to(dtype=dtype)


@dataclass(frozen=True)
class MSRMetadata:
    """Training-time knobs the guide needs, read from the LoRA safetensors header."""

    raw: dict[str, str]

    def _bool(self, key: str, default: bool = False) -> bool:
        value = self.raw.get(key, default)
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    def _float(self, key: str, default: float) -> float:
        try:
            return float(self.raw.get(key, default))
        except (TypeError, ValueError) as exc:
            raise MSRLoraError(f"invalid MSR LoRA metadata {key}={self.raw.get(key)!r}") from exc

    @property
    def reference_frames(self) -> int:
        """Reference slot length in frames (25 or 33), defaulting to 33."""
        try:
            frames = int(float(self.raw.get("reference_frames", 33)))
        except (TypeError, ValueError):
            return 33
        return frames if frames in (25, 33) else 33

    @property
    def slot_duration_seconds(self) -> float:
        return self._float("reference_audio_slot_duration_seconds", 5.0)

    @property
    def end_margin_seconds(self) -> float:
        return self._float("reference_audio_end_margin_seconds", 0.04)

    @property
    def audio_layout(self) -> str | None:
        return self.raw.get("reference_audio_rope_layout")

    @property
    def audio_sparse_slots(self) -> bool:
        return self._bool("reference_audio_sparse_slots", False)

    @property
    def reference_downscale_factor(self) -> int:
        return max(1, round(self._float("reference_downscale_factor", 1.0)))


@dataclass(frozen=True)
class MSRLora:
    """Everything the guide needs out of one MSR checkpoint."""

    path: str
    image_slots: SlotEmbedding
    audio_slots: SlotEmbedding | None
    metadata: MSRMetadata

    @property
    def supports_audio_references(self) -> bool:
        if self.audio_slots is None:
            return False
        # AVref checkpoints declare both the absolute-window layout and sparse
        # slots. A checkpoint without those declarations was trained on a
        # different audio convention and would silently misplace its clips.
        return self.metadata.audio_layout == SUPPORTED_AUDIO_LAYOUT


def _extract_slot_state(keys: list[str], f, prefixes) -> dict[str, torch.Tensor]:
    """Pull every tensor under *prefixes* into a short-keyed dict.

    ``f`` is an open ``safetensors.safe_open`` handle; tensors are materialised
    on demand so a multi-GB LoRA does not have to be read twice.
    """
    out: dict[str, torch.Tensor] = {}
    for key in keys:
        for prefix in prefixes:
            if key.startswith(prefix):
                out[key[len(prefix):]] = f.get_tensor(key)
                break
    return out


def _build_slot_embedding(state: dict[str, torch.Tensor], *, label: str) -> SlotEmbedding:
    missing = sorted(set(_REQUIRED_TENSORS) - set(state))
    if missing:
        raise MSRLoraError(
            f"the MSR LoRA declares {label} slot embeddings but these tensors are missing: "
            + ", ".join(missing)
        )
    frequencies = state["frequencies"]
    weight0 = state["net.0.weight"]
    bias0 = state["net.0.bias"]
    weight2 = state["net.2.weight"]
    bias2 = state["net.2.bias"]
    expected_features = 1 + 2 * frequencies.numel()
    if frequencies.ndim != 1 or weight0.ndim != 2 or weight0.shape[1] != expected_features:
        raise MSRLoraError(f"invalid {label} Fourier-MLP input shape")
    if bias0.shape != weight0.shape[:1] or weight2.ndim != 2 or weight2.shape[1] != weight0.shape[0]:
        raise MSRLoraError(f"invalid {label} Fourier-MLP hidden shape")
    if bias2.shape != weight2.shape[:1]:
        raise MSRLoraError(f"invalid {label} Fourier-MLP output shape")
    return SlotEmbedding(
        frequencies=frequencies.detach().clone(),
        weight0=weight0.detach().clone(),
        bias0=bias0.detach().clone(),
        weight2=weight2.detach().clone(),
        bias2=bias2.detach().clone(),
    )


def load_msr_lora(path: str) -> MSRLora:
    """Read slot embeddings + metadata from an MSR/AVref LoRA file.

    Raises :class:`MSRLoraError` when the file is a plain LoRA (no slot
    embeddings) — the caller should surface that to the user instead of
    generating a video that ignores the references.
    """
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        metadata = dict(f.metadata() or {})
        image_state_raw = _extract_slot_state(keys, f, IMAGE_SLOT_PREFIXES)
        audio_state_raw = _extract_slot_state(keys, f, AUDIO_SLOT_PREFIXES)

    if not image_state_raw:
        raise MSRLoraError(
            f"{path} contains no reference_slot_embedding weights; it is not an MSR "
            "multi-reference checkpoint."
        )
    image_slots = _build_slot_embedding(image_state_raw, label="image reference")
    audio_slots = _build_slot_embedding(audio_state_raw, label="audio reference") if audio_state_raw else None
    meta = MSRMetadata(raw=metadata)

    if image_slots.dim != 128:
        raise MSRLoraError(
            f"image slot embedding has dimension {image_slots.dim}, expected the LTX-2.5 "
            "video latent channel count (128)."
        )

    logger.info(
        "MSR LoRA %s: image slot dim=%d, audio slot dim=%s, reference_frames=%d, "
        "audio_layout=%s, slot=%.3fs margin=%.3fs",
        path,
        image_slots.dim,
        audio_slots.dim if audio_slots is not None else None,
        meta.reference_frames,
        meta.audio_layout,
        meta.slot_duration_seconds,
        meta.end_margin_seconds,
    )
    return MSRLora(path=path, image_slots=image_slots, audio_slots=audio_slots, metadata=meta)
