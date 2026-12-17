"""Per-instance DFR stage adapter; never patches upstream module globals."""
from dataclasses import replace


class ReferenceStage:
    def __init__(self, stage, *, video_items=None, audio_items=(), callback=None):
        self.stage = stage
        self.video_items = video_items
        self.audio_items = tuple(audio_items)
        self.callback = callback

    def __getattr__(self, name):
        return getattr(self.stage, name)

    def __call__(self, *args, modalities, **kwargs):
        if self.callback:
            self.callback()
        video, audio = modalities.video, modalities.audio
        if video is not None and self.video_items is not None:
            # Keep DFR's generated-keyframe and low-resolution reference items.
            video = replace(video, conditionings=[
                *video.conditionings, *self.video_items(video.latent),
            ])
        if audio is not None and self.audio_items:
            audio = replace(audio, conditionings=[*audio.conditionings, *self.audio_items])
        return self.stage(*args, modalities=replace(modalities, video=video, audio=audio), **kwargs)


def stage_2_reference_request(request, strength):
    """Keep enabled image guidance at full strength and scale only audio."""
    from app.config import parse_unit_strength

    strength = parse_unit_strength(strength, "msr_stage_2")
    return replace(
        request,
        reference_strength=1.0 if strength else 0.0,
        audio_reference_strength=request.audio_reference_strength * strength,
    )
