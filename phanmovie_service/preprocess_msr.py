"""MSR-specific prompt pre-processing.

The ``msr_two_stages`` workflow conditions on *numbered* reference slots. Its
enhanced prompt therefore is not a single paragraph: it is a fixed block per
reference image -- ``Image1: <desc>``, ``Image2: <desc>``, ... -- followed by
optional ``AudioN`` bindings and finally the narrative, which refers to the
references as ``ImageN`` instead of naming the subjects.

One chat-completions call produces a JSON object with one key per image slot
plus ``enhanced_prompt``; this module validates the shape and assembles the
final prompt string. The assembly is deterministic: slot numbering mirrors the
pipeline's ``slot_order`` (subjects in input order, background last), so the
string this module emits is the only source of truth for what the model said
about which slot.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Sequence

from phanmovie_service.preprocess import (
    EnhancerConfig,
    PreprocessError,
    check_rewrite,
    image_to_data_url,
    predict_prompt_len,
)

logger = logging.getLogger(__name__)

MAX_IMAGE_SLOTS = 4


@dataclass(frozen=True)
class MsrReferences:
    """Reference media for one MSR enhancement call.

    ``subject_uris`` and ``background_uri`` are the request-side paths/URLs,
    in pipeline slot order (slot ``i+1`` = ``subject_uris[i]``, background last).
    ``audio_slots`` is the set of slot ids that have an audio reference
    attached (``1`` for ``audio_ref1``, ``2`` for ``audio_ref2``); an audio
    slot must point at an image that actually exists.
    """

    subject_uris: tuple[str, ...]
    background_uri: str | None
    audio_slots: frozenset[int]
    auto_background: bool = False

    @property
    def num_subjects(self) -> int:
        return len(self.subject_uris)

    @property
    def has_background(self) -> bool:
        return self.background_uri is not None

    @property
    def num_images(self) -> int:
        return self.num_subjects + (1 if self.has_background else 0)

    @property
    def background_slot(self) -> int | None:
        return self.num_subjects + 1 if self.has_background else None

    def validate_against(self, workflow_name: str) -> None:
        """Reject layouts the pipeline / prompt format cannot express."""
        limit = MAX_IMAGE_SLOTS + int(self.auto_background and not self.has_background)
        if not (1 <= self.num_subjects <= limit):
            raise PreprocessError(
                f"{workflow_name}: need 1..{MAX_IMAGE_SLOTS} subject references, "
                f"got {self.num_subjects}", code="E1004" if not self.num_subjects else "E1005",
            )
        if self.num_images > MAX_IMAGE_SLOTS + 1:
            raise PreprocessError(
                f"{workflow_name}: {self.num_subjects} subjects + background exceeds "
                f"{MAX_IMAGE_SLOTS + 1} image slots", code="E1005",
            )
        for slot in sorted(self.audio_slots):
            if slot < 1 or slot > 2:
                raise PreprocessError(
                    f"{workflow_name}: audio reference must bind to slot 1 or 2, got slot {slot}", code="E1005",
                )
            if slot > self.num_subjects:
                raise PreprocessError(
                    f"{workflow_name}: audio_ref{slot} has no subject image slot "
                    f"(only {self.num_subjects} subjects)", code="E1005",
                )


# ---------------------------------------------------------------------------
# Request payload
# ---------------------------------------------------------------------------


def _msr_task_header(num_subjects: int, has_background: bool, n_words: int) -> str:
    """Instruction text the model sees, tailored to the actual slot layout."""
    image_keys = [f'"Image{i}"' for i in range(1, num_subjects + 1)]
    example_names = " and ".join(f"Image{i}" for i in range(1, num_subjects + 1))
    lines = [
        "# User's prompt:",
        "{prompt}",
        "",
        "# Task:",
        "Read every reference image and enhance the user's prompt following your "
        "system instructions. If more than 2 cuts are requested in the user's prompt, rewrite it to use no more than two cuts while preserving the original intent and key visual details. The video is conditioned on numbered reference slots:",
    ]
    for i in range(1, num_subjects + 1):
        lines.append(f'- Image{i} = subject reference image {i} (attached below)')
    if has_background:
        bg = num_subjects + 1
        lines.append(
            f'- Image{bg} = the BACKGROUND / scene image (attached below). '
            'It is the LAST attached image.'
        )
    lines += [
        "",
        "Answer with ONE JSON object and NOTHING else. Its keys are exactly:",
        "- " + ", ".join(image_keys) + ": English description of that image, < 20 words.",
    ]
    if has_background:
        bg = num_subjects + 1
        lines.append(
            f'- "Image{bg}": English description of the scene image, < 20 words. '
        )
    lines += [
        '- "enhanced_prompt": the enhanced video prompt '
        f"(~{n_words} words). Refer to the subjects by their slot names "
        f'({example_names}) instead of describing them, e.g. the cat (Image1); '
        + (
            f'refer to the scene as "Image{num_subjects + 1}" when the location matters, e.g. the garden (Image2). '
            if has_background
            else ""
        )
        + "Follow the guidance for style, camera and audio (dialogue, ambience).",
        "",
        "Example shape (values abbreviated): "
        + json.dumps(
            {
                **{f"Image{i}": "..." for i in range(1, num_subjects + 1)},
                **({"Image%d" % (num_subjects + 1): "..."} if has_background else {}),
                "enhanced_prompt": "<English, except the quoted dialogue>",
            },
            ensure_ascii=False,
        ),
    ]
    return "\n".join(lines)


def _msr_payload(
    cfg: EnhancerConfig,
    prompt: str,
    image_data_urls: Sequence[str],
    *,
    num_subjects: int,
    has_background: bool,
    guidance: str,
    duration: int | float | None,
) -> dict[str, Any]:
    """Multi-part user message: task text first, then one image part per slot."""
    from phanmovie_service.preprocess import _messages_payload  # reuse temperature/max_tokens/stream handling

    n_words = predict_prompt_len(duration)
    header = _msr_task_header(num_subjects, has_background, n_words).replace(
        "{prompt}", prompt
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": header}]
    for i, url in enumerate(image_data_urls, start=1):
        content.append({"type": "text", "text": f"Image{i}:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": url},
                "min_pixels": 640 * 360,
                "max_pixels": 854 * 480,
            }
        )
    payload = _messages_payload(cfg, [{"role": "user", "content": content}], guidance)
    # Ask for structured output when the router supports it; harmless otherwise.
    payload["response_format"] = {"type": "json_object"}
    return payload


# ---------------------------------------------------------------------------
# Response assembly
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse the model's answer as a JSON object.

    Tolerates a leading/trailing code fence and prose around the object
    (first ``{`` to last ``}``); the values themselves are never rewritten.
    """
    candidate = text.strip()
    candidate = _FENCE_RE.sub("", candidate).strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            raise PreprocessError(
                "MSR enhancer did not return a JSON object; got: " + candidate[:200]
            ) from None
        try:
            obj = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as e:
            raise PreprocessError(f"MSR enhancer returned malformed JSON: {e}") from e
    if not isinstance(obj, dict):
        raise PreprocessError("MSR enhancer JSON is not an object")
    return obj


def assemble_msr_prompt(obj: dict[str, Any], refs: MsrReferences) -> str:
    """Validate the model's JSON and build the MSR-format prompt string."""
    expected_keys = {f"Image{i}" for i in range(1, refs.num_images + 1)}
    unknown = set(obj) - expected_keys - {"enhanced_prompt"}
    if unknown:
        print(
            "Warning:\n"
            f"MSR enhancer returned unexpected keys {sorted(unknown)}; "
            f"expected only {sorted(expected_keys)} plus 'enhanced_prompt'"
        )
    missing = [k for k in sorted(expected_keys) if k not in obj]
    if missing:
        raise PreprocessError(f"MSR enhancer omitted required keys {missing}")
    enhanced = obj.get("enhanced_prompt")
    if not isinstance(enhanced, str) or not enhanced.strip():
        raise PreprocessError("MSR enhancer returned an empty enhanced_prompt")

    blocks: list[str] = []
    for i in range(1, refs.num_images + 1):
        key = f"Image{i}"
        desc = obj[key]
        if not isinstance(desc, str) or not desc.strip():
            raise PreprocessError(f"MSR enhancer returned an empty description for {key}")
        desc = desc.strip()
        if refs.background_slot == i:
            # Assembler owns the "Scene." prefix so the model cannot forget it.
            desc = "Scene. " + desc
        blocks.append(f"{key}: {desc}")

    for slot in sorted(refs.audio_slots):
        blocks.append(f"Audio{slot}: the reference audio belongs to Image{slot}.")

    blocks.append(enhanced.strip())
    return "\n\n".join(blocks)


def parse_and_assemble(raw_text: str, refs: MsrReferences) -> tuple[str, dict[str, Any]]:
    """Full post-call step: parse JSON, assemble prompt, return both."""
    obj = _extract_json_object(raw_text)
    prompt = assemble_msr_prompt(obj, refs)
    return prompt, obj


# ---------------------------------------------------------------------------
# Entry point used by the job path
# ---------------------------------------------------------------------------


def _auto_background_header(prompt: str, refs: MsrReferences, duration) -> str:
    protected = ', '.join(f'Image{i}' for i in sorted(refs.audio_slots)) or 'none'
    return (
        "# User's prompt:\n" + prompt + "\n\n# Task:\n"
        "In ONE response, classify the attached references and enhance the prompt following "
        "the system's existing MSR video prompt rules (no more than two cuts). "
        "Input ImageN numbers are the attachment order. Return ONE JSON object with "
        "background_image_index (an integer input index, or null), Image1 through "
        f"Image{refs.num_images} (nonempty English descriptions under 20 words each), "
        f"and enhanced_prompt (~{predict_prompt_len(duration)} words). "
        "Select at most ONE clearly scene-only background, only when supported by the user's "
        "intent. A person/product in a scene is not automatically a background. When uncertain "
        "return null. Do not turn every image into a background. "
        f"These inputs own audio and MUST remain subjects: {protected}. "
        "Describe ALL images and use ORIGINAL input ImageN numbers in enhanced_prompt, "
        "including the scene reference. Do not renumber: the server moves the background last "
        "and remaps all numbers. AudioN belongs to input ImageN. Preserve quoted dialogue "
        "in its original language; cover action, camera and sound."
    )


def _parse_auto_background(text: str, refs: MsrReferences, workflow_name: str):
    obj = _extract_json_object(text)
    if 'background_image_index' not in obj:
        raise PreprocessError('MSR classifier omitted background_image_index')
    bg = obj.pop('background_image_index')
    if bg is not None and (type(bg) is not int or not 1 <= bg <= refs.num_images):
        raise PreprocessError('background_image_index must be null or a valid integer input index')
    if bg in refs.audio_slots:
        raise PreprocessError('a reference owning audio cannot be classified as background')
    order = [i for i in range(1, refs.num_images + 1) if i != bg]
    resolved = MsrReferences(tuple(refs.subject_uris[i-1] for i in order),
                             refs.subject_uris[bg-1] if bg else None,
                             frozenset(order.index(i) + 1 for i in refs.audio_slots))
    resolved.validate_against(workflow_name)
    # Validate every original description before remapping anything.
    assemble_msr_prompt(obj, MsrReferences(refs.subject_uris, None, refs.audio_slots))
    mapping = {old: new for new, old in enumerate(order + ([bg] if bg else []), 1)}
    audio_mapping = {old: order.index(old) + 1 for old in refs.audio_slots}
    def remap(match):
        kind, number = match.group(1), int(match.group(2))
        table = mapping if kind.lower() == 'image' else audio_mapping
        if number not in table:
            raise PreprocessError(f'MSR enhancer referenced unknown {kind}{number}')
        return ('Image' if kind.lower() == 'image' else 'Audio') + str(table[number])
    def rewrite(value):
        return re.sub(r'\b(Image|Audio)\s*(\d+)\b', remap, value, flags=re.I)
    remapped = {f'Image{new}': rewrite(obj[f'Image{old}']) for old, new in mapping.items()}
    remapped['enhanced_prompt'] = rewrite(obj['enhanced_prompt'])
    assembled = assemble_msr_prompt(remapped, resolved)
    layout = {'background_input_index': bg, 'subject_input_indices': order,
              'input_to_slot': {str(k): v for k, v in mapping.items()},
              'audio_input_to_slot': {str(k): v for k, v in audio_mapping.items()}}
    return assembled, remapped, resolved, layout


def enhance_msr(
    prompt: str,
    refs: MsrReferences,
    *,
    cfg: EnhancerConfig,
    workflow_name: str,
    guidance: str | None = None,
    duration: int | float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Try models in priority order until a valid MSR-format rewrite succeeds."""
    from phanmovie_service.preprocess import (
        chat_once, ensure_configured, load_guidance, response_diagnostics, run_with_models,
    )

    ensure_configured(cfg)
    refs.validate_against(workflow_name)
    guidance = guidance if guidance is not None else load_guidance(cfg.guidance_path)
    data_urls = [image_to_data_url(u) for u in refs.subject_uris]
    if refs.background_uri:
        data_urls.append(image_to_data_url(refs.background_uri))
    payload = _msr_payload(
        cfg,
        prompt,
        data_urls,
        num_subjects=refs.num_subjects,
        has_background=refs.has_background,
        guidance=guidance,
        duration=duration,
    )

    if refs.auto_background:
        if refs.has_background:
            raise PreprocessError('automatic classification cannot override an explicit background', code="E1005")
        payload['messages'][-1]['content'][0]['text'] = _auto_background_header(prompt, refs, duration)

    # Assemble the prompt only after the entire JSON answer has arrived.
    def attempt(candidate):
        with response_diagnostics() as details:
            text = chat_once(candidate, {**payload, "model": candidate.model}, response_details=details)
            if not text.strip():
                raise PreprocessError("prompt enhancer returned an empty response", code="E2007")
            try:
                if refs.auto_background:
                    result = _parse_auto_background(text, refs, workflow_name)
                else:
                    assembled, parsed = parse_and_assemble(text, refs)
                    result = assembled, parsed, refs, None
            except PreprocessError as exc:
                # A layout produced by the model is part of output validation.
                raise PreprocessError(str(exc), code="E2009") from exc
            # JSON escapes can hide the refusal marker until after decoding.
            check_rewrite(result[0])
            return result

    (assembled, parsed, resolved, layout), model = run_with_models(cfg, attempt)
    refs = resolved
    logger.info(
        "preprocessed MSR prompt for %s with %s: %d subjects%s, %d audio slots (%d -> %d chars)",
        workflow_name,
        model,
        refs.num_subjects,
        "+background" if refs.has_background else "",
        len(refs.audio_slots),
        len(prompt),
        len(assembled),
    )
    return assembled, {
        **({"reference_layout": layout, "background_detection": "automatic"} if layout else {}),
        "kind": "msr_llm_rewrite",
        "model": model,
        "num_subjects": refs.num_subjects,
        "has_background": refs.has_background,
        "audio_slots": sorted(refs.audio_slots),
        "original_prompt": prompt,
        "enhanced_prompt": assembled,
        "image_descriptions": {k: v for k, v in parsed.items() if k.startswith("Image")},
    }


__all__ = [
    "MAX_IMAGE_SLOTS",
    "MsrReferences",
    "assemble_msr_prompt",
    "enhance_msr",
    "parse_and_assemble",
]
