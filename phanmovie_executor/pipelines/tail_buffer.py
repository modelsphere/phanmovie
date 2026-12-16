"""Pixel-space tail removal, after decoding the complete buffered sequence."""
from dataclasses import replace

TAIL_BUFFER_FRAMES = 8  # one causal VAE temporal cell, before optional fps doubling


class BufferedDurationPredictor:
    def __init__(self, predictor):
        self.predictor = predictor

    def __call__(self, *args, **kwargs):
        return self.predictor(*args, **kwargs) + TAIL_BUFFER_FRAMES


def keep_video_frames(video, num_frames):
    """Yield a prefix but drain the decoder, including discarded tail chunks.

    Chunks are decoded RGB tensors shaped [frames, height, width, channels].
    Never retain the full clip or write a pre-trim video. Exhaustion is important
    for decoder cleanup and for completing its work under inference mode.
    """
    remaining = num_frames
    try:
        for chunk in video:
            take = min(remaining, chunk.shape[0])
            if take:
                yield chunk[:take]
                remaining -= take
        if remaining:
            raise ValueError(f"decoder returned {remaining} fewer frames than requested")
    finally:
        close = getattr(video, "close", None)
        if close:
            close()


def trim_decoded_output(result, *, num_frames, fps):
    if num_frames <= 0 or num_frames > result.num_frames:
        raise ValueError("invalid output frame budget")
    audio = result.audio
    if audio is not None:
        samples = round(num_frames * audio.sampling_rate / fps)
        audio = replace(audio, waveform=audio.waveform[..., :samples])
    return result._replace(
        video=keep_video_frames(result.video, num_frames),
        audio=audio,
        num_frames=num_frames,
    )
