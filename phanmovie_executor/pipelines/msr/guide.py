"""MSR multi-reference conditioning for LTX-2.5.

The guide follows the training layout used by ComfyUI-LTX2.5-MSR.

* every reference image is VAE-encoded as its own ``reference_frames``-long clip
  (25 or 33 frames) at the target latent resolution,
* the LoRA's learned *slot embedding* for that slot id is broadcast over the
  latent channels and added,
* the clip is appended as clean keyframe tokens whose temporal RoPE position is
  shifted by a small negative pixel offset (``-(N - slot_index)``), giving each
  slot a stable identity,
* optional audio references are appended to the audio sequence, each one
  right-aligned inside its own absolute window on the image-slot timeline.

The transformer applies the LoRA, and msr_lora loads the slot embeddings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from phanmovie_executor.pipelines.msr.msr_lora import SUPPORTED_AUDIO_LAYOUT, MSRLora

logger = logging.getLogger(__name__)

#: MSR checkpoints are trained on at most four subject slots plus a background.
MAX_SUBJECT_SLOTS = 4
MAX_TOTAL_SLOTS = 1 + MAX_SUBJECT_SLOTS


@dataclass(frozen=True)
class ReferenceImage:
    """One reference still.

    ``is_background`` selects the background resize rule (cover + center crop)
    instead of the identity-preserving rule (contain + white padding).
    Background always occupies the highest occupied slot id.
    """

    path: str
    is_background: bool = False


# ---------------------------------------------------------------------------
# Image decode / resize (mirrors ComfyUI-LTX2.5-MSR exactly)
# ---------------------------------------------------------------------------


def _aspect_family(width: int, height: int) -> str:
    ratio = width / height
    if ratio >= 1.25:
        return "landscape"
    if ratio <= 0.8:
        return "portrait"
    return "square"


def _resize_cover(images: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Cover the target and center-crop the overflow (ComfyUI ``crop="center"``)."""
    old_h, old_w = images.shape[-2], images.shape[-1]
    old_aspect = old_w / old_h
    new_aspect = width / height
    x = 0
    y = 0
    if old_aspect > new_aspect:
        x = round((old_w - old_w * (new_aspect / old_aspect)) / 2)
    elif old_aspect < new_aspect:
        y = round((old_h - old_h * (old_aspect / new_aspect)) / 2)
    if x or y:
        images = images[..., y : old_h - y, x : old_w - x]
    return torch.nn.functional.interpolate(images, size=(height, width), mode="bilinear")


def _resize_contain_white(images: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Fit the whole image inside the target, centred on a white canvas."""
    src_h, src_w = images.shape[-2], images.shape[-1]
    scale = min(width / src_w, height / src_h)
    resized_w = max(1, min(width, round(src_w * scale)))
    resized_h = max(1, min(height, round(src_h * scale)))
    resized = torch.nn.functional.interpolate(images, size=(resized_h, resized_w), mode="bilinear")
    canvas = torch.ones(
        (*images.shape[:-2], height, width), dtype=images.dtype, device=images.device
    )
    left = (width - resized_w) // 2
    top = (height - resized_h) // 2
    canvas[..., top : top + resized_h, left : left + resized_w] = resized
    return canvas


def resize_reference(
    images: torch.Tensor, width: int, height: int, *, is_background: bool
) -> torch.Tensor:
    """Resize one reference ``(..., 3, H, W)`` to the target size using the MSR rules.

    Background always covers the canvas. A reference whose aspect family matches
    the target and that is at least as large is cropped to cover; everything else
    is padded with white so the subject is never cut. This mirrors the training
    policy recorded in the checkpoint metadata (``reference_resolution_policy``).
    """
    if is_background:
        return _resize_cover(images, width, height)

    src_h, src_w = images.shape[-2], images.shape[-1]
    if src_w == width and src_h == height:
        return images

    same_family = _aspect_family(src_w, src_h) == _aspect_family(width, height)
    source_is_smaller = src_w <= width and src_h <= height
    if same_family and not source_is_smaller:
        return _resize_cover(images, width, height)
    return _resize_contain_white(images, width, height)


def load_reference_pixels(path: str, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Decode a reference still to a VAE-range ``(1, 3, H, W)`` tensor.

    Unlike ordinary image conditioning, MSR references are *not* re-compressed
    through H.264: the guide is encoded from the source pixels at the target
    resolution, exactly as the ComfyUI node does.
    """
    from phanmovie_executor.pipelines.media_inputs import decode_image

    array = decode_image(path)  # oriented, sRGB, uint8 (H, W, 3)
    image = torch.tensor(array, dtype=torch.float32, device=device)
    image = image.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W) in [0, 255]
    return (image / 127.5 - 1.0).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Video guide
# ---------------------------------------------------------------------------


def slot_order(references: Sequence[ReferenceImage]) -> list[ReferenceImage]:
    """Subjects in input order, then the background (which takes the last slot id)."""
    return [ref for ref in references if not ref.is_background] + [
        ref for ref in references if ref.is_background
    ]


class MSRReferenceGuide:
    """Append one reference clip as clean, negatively-positioned guide tokens.

    Equivalent to ComfyUI's ``LTXVAddGuide.append_keyframe`` as the MSR node calls
    it with causal alignment for every slot.

    * tokens come from the VAE-encoded reference clip,
    * their RoPE temporal coordinate is shifted by ``frame_idx`` pixel frames
      (negative for MSR slots) and scaled to seconds by the target fps,
    * they are appended with ``denoise_mask = 1 - strength`` so their content is
      kept and only influences the target through attention,
    * ``clear_conditioning`` drops them again after denoising.
    """

    def __init__(
        self,
        *,
        keyframes: torch.Tensor,
        frame_idx: int,
        strength: float,
        scale_factors: Any,
    ) -> None:
        self.keyframes = keyframes
        self.frame_idx = int(frame_idx)
        self.strength = float(strength)
        self.scale_factors = scale_factors

    def apply_to(self, latent_state: Any, latent_tools: Any) -> Any:
        from dataclasses import replace

        from phanmovie_executor.pipelines.latents import get_pixel_coords
        from phanmovie_executor.pipelines.conditioning import extend_keyframes_mask, update_attention_mask
        from phanmovie_executor.pipelines.latents import DenoiseMask, VideoLatentShape

        tokens = latent_tools.patchifier.patchify(self.keyframes)
        latent_coords = latent_tools.patchifier.get_patch_grid_bounds(
            output_shape=VideoLatentShape.from_torch_shape(self.keyframes.shape),
            device=self.keyframes.device,
        )
        # MSR encodes every still as a standalone causal clip, so the first latent
        # frame spans one pixel frame -- the same treatment frame 0 of a video gets.
        positions = get_pixel_coords(
            latent_coords=latent_coords,
            scale_factors=self.scale_factors,
            causal_fix=True,
        ).to(dtype=torch.float32)
        positions[:, 0, ...] += self.frame_idx
        positions[:, 0, ...] = positions[:, 0, ...] / latent_tools.fps

        denoise_mask = torch.full(
            size=(*tokens.shape[:2], 1),
            fill_value=1.0 - self.strength,
            device="cpu",
            dtype=latent_state.denoise_mask.tensor.dtype,
        )
        attention_mask = update_attention_mask(
            latent_state=latent_state,
            attention_mask=None,
            num_noisy_tokens=latent_tools.target_shape.token_count(),
            num_new_tokens=tokens.shape[1],
            batch_size=tokens.shape[0],
            device=tokens.device,
            dtype=tokens.dtype,
        )

        return replace(
            latent_state,
            latent=torch.cat([latent_state.latent, torch.zeros_like(tokens)], dim=1),
            denoise_mask=DenoiseMask(
                torch.cat([latent_state.denoise_mask.tensor, denoise_mask], dim=1)
            ),
            positions=torch.cat([latent_state.positions, positions], dim=2),
            clean_latent=torch.cat([latent_state.clean_latent, tokens], dim=1),
            attention_mask=attention_mask,
            # Reference slots are ordinary guidance, never keyframe slots.
            keyframes_mask=extend_keyframes_mask(latent_state, tokens.shape[1], marked=False),
        )


def encode_reference(
    encoder: Any,
    image: torch.Tensor,
    *,
    latent_width: int,
    latent_height: int,
    scale_factors: Any,
    reference_frames: int,
    is_background: bool,
    downscale: int = 1,
    tile_size: int | None = None,
) -> torch.Tensor:
    """Encode one still into a ``(1, C, F', h, w)`` guide latent.

    Args:
        encoder: a loaded ``VideoEncoder``.
        image: ``(1, 3, H, W)`` in ``[-1, 1]``.
        latent_width / latent_height: the *target* latent spatial size.
        scale_factors: the video VAE's ``SpatioTemporalScaleFactors``.
        reference_frames: 25 or 33.
        is_background: background resize policy.
        downscale: ``reference_downscale_factor`` from the LoRA metadata.
        tile_size: when given, encode in spatial tiles of this size.
    """
    if downscale != 1:
        raise ValueError(
            f"reference_downscale_factor={downscale} is not supported; MSR checkpoints for "
            "LTX-2.5 declare 1."
        )
    target_w = int(latent_width * scale_factors.width / downscale)
    target_h = int(latent_height * scale_factors.height / downscale)
    pixels = resize_reference(image, target_w, target_h, is_background=is_background)

    keep = ((reference_frames - 1) // scale_factors.time) * scale_factors.time + 1
    # A still has no temporal extent yet: repeat it into the `keep`-frame clip the
    # VAE expects, exactly like ComfyUI's `image.repeat(reference_frames, ...)`.
    pixels = pixels.unsqueeze(2).expand(-1, -1, keep, -1, -1).contiguous()  # (1, 3, F, H, W)

    if tile_size:
        from phanmovie_executor.pipelines.tiling import DimensionSizeConfig, TileSizeConfig

        overlap = max(64, tile_size // 4)
        tiling = TileSizeConfig(
            height=DimensionSizeConfig(tile_size=tile_size, overlap=overlap),
            width=DimensionSizeConfig(tile_size=tile_size, overlap=overlap),
        )
        return encoder.tiled_encode(pixels, tiling)
    return encoder(pixels)


def build_video_guide_items(
    *,
    references: Sequence[ReferenceImage],
    encoder: Any,
    latent_width: int,
    latent_height: int,
    scale_factors: Any,
    reference_frames: int,
    strength: float,
    msr: MSRLora,
    device: torch.device,
    dtype: torch.dtype,
    tile_size: int | None = None,
) -> list[Any]:
    """Build one keyframe conditioning item per reference, in slot order.

    Each item appends ``reference_frames``-worth of clean tokens at the slot's
    negative temporal offset, after adding that slot's learned embedding.
    """
    from phanmovie_executor.pipelines.conditioning import ConditioningItemAttentionStrengthWrapper

    ordered = slot_order(references)
    num_slots = len(ordered)

    items: list[Any] = []
    total_tokens = 0
    for slot_index, ref in enumerate(ordered):
        slot_id = slot_index + 1
        image = load_reference_pixels(ref.path, device=device, dtype=dtype)
        guide = encode_reference(
            encoder,
            image,
            latent_width=latent_width,
            latent_height=latent_height,
            scale_factors=scale_factors,
            reference_frames=reference_frames,
            is_background=ref.is_background,
            downscale=msr.metadata.reference_downscale_factor,
            tile_size=tile_size,
        )
        embedding = msr.image_slots(slot_id, device=guide.device, dtype=guide.dtype)
        if embedding.numel() != guide.shape[1]:
            raise ValueError(
                f"slot embedding dim {embedding.numel()} != guide latent channels {guide.shape[1]}"
            )
        guide = guide + embedding.view(1, -1, 1, 1, 1)

        # MSR places slot k at -(N - k) pixel frames: the last slot sits closest
        # to t=0 and each earlier slot is one frame further back.
        frame_offset = -(num_slots - slot_index)
        item: Any = MSRReferenceGuide(
            keyframes=guide,
            frame_idx=frame_offset,
            strength=strength,
            scale_factors=scale_factors,
        )
        if strength < 1.0:
            item = ConditioningItemAttentionStrengthWrapper(item, attention_mask=strength)
        items.append(item)
        total_tokens += int(guide.shape[2] * guide.shape[3] * guide.shape[4])
        logger.info(
            "[MSR] slot %d/%d %s: offset=%d guide=%s",
            slot_id,
            num_slots,
            "background" if ref.is_background else "reference",
            frame_offset,
            tuple(guide.shape),
        )
    logger.info("[MSR] video guide: %d slots, %d reference tokens", num_slots, total_tokens)
    return items


# ---------------------------------------------------------------------------
# Audio guide (AVref)
# ---------------------------------------------------------------------------


def maximum_audio_tokens(patchifier: Any, slot_duration: float) -> int:
    """Tokens whose start time fits inside a ``slot_duration``-second window."""
    token_seconds = (
        patchifier.hop_length * patchifier.audio_latent_downsample_factor / patchifier.sample_rate
    )
    probe_count = max(8, int(slot_duration / token_seconds) + 8)
    ends = patchifier._get_audio_latent_time_in_sec(
        1, probe_count + 1, torch.float32, torch.device("cpu")
    )
    return max(1, int((ends <= slot_duration + 1e-6).sum().item()))


def audio_tokens_from_latent(latent: torch.Tensor) -> torch.Tensor:
    """``(B, C, T, F)`` audio latent -> ``(B, T, C*F)`` token sequence."""
    if latent.ndim != 4:
        raise ValueError(f"audio latent must be [B, C, T, F], got {tuple(latent.shape)}")
    batch, channels, steps, bins = latent.shape
    if batch != 1 or steps < 1:
        raise ValueError("an audio reference must contain one non-empty clip")
    return latent.permute(0, 2, 1, 3).reshape(batch, steps, channels * bins)


def audio_slot_window(
    *, slot_id: int, num_image_slots: int, slot_duration: float, end_margin: float
) -> tuple[float, float]:
    """Absolute ``[start, end)`` seconds of one audio slot on the reference timeline.

    With ``N`` image slots each ``slot_duration`` long, slot ``k`` ends at
    ``-(N - k) * duration - margin`` so the whole reference block ends just
    before ``t = 0``, where the target audio starts.
    """
    end = -((num_image_slots - slot_id) * slot_duration) - end_margin
    return end - slot_duration, end


def build_audio_reference_item(
    *,
    slot_id: int,
    latent: torch.Tensor,
    num_image_slots: int,
    msr: MSRLora,
    patchifier: Any,
    strength: float = 1.0,
) -> Any:
    """Build the audio-side reference item for one clip.

    The clip is right-aligned inside its slot window and truncated from the tail
    when it overruns it. Missing clips simply have no item, which leaves their
    window empty without shifting any later clip — the AVref sparse-slot
    contract the LoRA was trained with.
    """
    from phanmovie_executor.pipelines.conditioning import AudioConditionByReferenceLatent
    from phanmovie_executor.pipelines.latents import AudioLatentShape

    if msr.audio_slots is None:
        raise ValueError("this MSR checkpoint has no audio reference slot embeddings")
    if not 1 <= slot_id <= num_image_slots:
        raise ValueError(
            f"audio_ref{slot_id} has no matching image slot (only {num_image_slots} images)"
        )

    meta = msr.metadata
    slot_duration = meta.slot_duration_seconds
    end_margin = meta.end_margin_seconds
    max_tokens = maximum_audio_tokens(patchifier, slot_duration)

    tokens = audio_tokens_from_latent(latent)
    if tokens.shape[1] > max_tokens:
        logger.warning(
            "[MSR] audio_ref%d truncated from %d to %d tokens to fit its %.3fs slot",
            slot_id,
            tokens.shape[1],
            max_tokens,
            slot_duration,
        )
        tokens = tokens[:, :max_tokens]

    embedding = msr.audio_slots(slot_id, device=tokens.device, dtype=tokens.dtype)
    if embedding.numel() != tokens.shape[-1]:
        raise ValueError(
            f"audio slot embedding dim {embedding.numel()} != token dim {tokens.shape[-1]}"
        )
    tokens = tokens + embedding.view(1, 1, -1)

    positions = patchifier.get_patch_grid_bounds(
        output_shape=AudioLatentShape(
            batch=1, channels=latent.shape[1], frames=tokens.shape[1], mel_bins=latent.shape[3]
        ),
        device=tokens.device,
    ).to(dtype=torch.float32)
    _, slot_end = audio_slot_window(
        slot_id=slot_id,
        num_image_slots=num_image_slots,
        slot_duration=slot_duration,
        end_margin=end_margin,
    )
    shift = slot_end - positions[:, :, -1, 1]
    positions = positions + shift[:, :, None, None]

    logger.info(
        "[MSR] audio_ref%d: %d tokens in window [%.3f, %.3f]s",
        slot_id,
        tokens.shape[1],
        float(positions[0, 0, 0, 0]),
        float(positions[0, 0, -1, 1]),
    )
    return AudioConditionByReferenceLatent(tokens, positions, strength=strength)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_reference_layout(references: Sequence[ReferenceImage]) -> None:
    """Reject layouts the guide cannot express (same rules as the ComfyUI node)."""
    subjects = [r for r in references if not r.is_background]
    backgrounds = [r for r in references if r.is_background]
    if not references:
        raise ValueError("at least one reference image is required")
    if len(subjects) > MAX_SUBJECT_SLOTS:
        raise ValueError(
            f"at most {MAX_SUBJECT_SLOTS} subject references are supported, got {len(subjects)}"
        )
    if len(backgrounds) > 1:
        raise ValueError(f"at most one background image is supported, got {len(backgrounds)}")


def validate_audio_layout(
    audio_slots: Sequence[int], images: Sequence[ReferenceImage], msr: MSRLora
) -> None:
    """Audio refs must map onto contiguous ``pic1..picN`` and an AVref checkpoint."""
    if not audio_slots:
        return
    if not msr.supports_audio_references:
        if msr.audio_slots is None:
            raise ValueError(
                "audio references require an AVref MSR checkpoint (this LoRA has no "
                "reference_audio_slot_embedding weights)"
            )
        raise ValueError(
            "this MSR checkpoint declares reference_audio_rope_layout="
            f"{msr.metadata.audio_layout!r}; only {SUPPORTED_AUDIO_LAYOUT!r} is implemented. "
            "Use an AVref checkpoint or drop the audio references."
        )
    subjects = [r for r in images if not r.is_background]
    if not subjects:
        raise ValueError("audio references require numbered image references")
    for slot in sorted(audio_slots):
        if slot > len(subjects):
            raise ValueError(
                f"audio_ref{slot} is set but pic{slot} is missing "
                f"(only {len(subjects)} numbered images were supplied)"
            )


def estimate_reference_tokens(
    num_slots: int,
    latent_width: int,
    latent_height: int,
    scale_factors: Any,
    reference_frames: int,
) -> int:
    """Token cost of the video guide at one stage's latent resolution.

    ``latent_width`` / ``latent_height`` are the *latent* grid size (already divided
    by ``scale_factors``); only the frame count is derived from ``scale_factors``.
    """
    frames = ((reference_frames - 1) // scale_factors.time) + 1
    return num_slots * frames * latent_width * latent_height


def check_reference_budget(msr: MSRLora, estimated_tokens: int) -> None:
    """Warn when the guide outgrows the token budget the checkpoint was trained with."""
    raw = msr.metadata.raw.get("max_reference_tokens")
    if raw is None:
        return
    try:
        budget = int(float(raw))
    except (TypeError, ValueError):
        return
    if estimated_tokens > budget:
        logger.warning(
            "[MSR] guide appends ~%d reference tokens, above the checkpoint's training budget "
            "of %d; identity fidelity may degrade at this resolution",
            estimated_tokens,
            budget,
        )


__all__ = [
    "MAX_SUBJECT_SLOTS",
    "MAX_TOTAL_SLOTS",
    "ReferenceImage",
    "audio_slot_window",
    "audio_tokens_from_latent",
    "build_audio_reference_item",
    "build_video_guide_items",
    "check_reference_budget",
    "encode_reference",
    "estimate_reference_tokens",
    "load_reference_pixels",
    "maximum_audio_tokens",
    "resize_reference",
    "slot_order",
    "validate_audio_layout",
    "validate_reference_layout",
]
