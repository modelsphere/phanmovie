"""Generate a temporal-cell buffer and remove it only after pixel decoding."""
import logging

from app.workflows.base import AutoDuration

from phanmovie_executor.pipelines.dfr.generation import DFRGeneration
from phanmovie_executor.pipelines.tail_buffer import (
    TAIL_BUFFER_FRAMES,
    BufferedDurationPredictor,
    trim_decoded_output,
)


logger = logging.getLogger(__name__)


class TailBufferedDFRPipeline(DFRGeneration):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.duration_predictor is not None:
            self.duration_predictor = BufferedDurationPredictor(self.duration_predictor)

    def __call__(self, *, frame_rate, num_frames=AutoDuration(),
                 temporal_upscalings=0, **kwargs):
        # For auto-duration, BufferedDurationPredictor adds the cell after the
        # original duration head resolves the user's frame budget.
        generated_frames = num_frames + TAIL_BUFFER_FRAMES if isinstance(num_frames, int) else num_frames
        result = super().__call__(
            frame_rate=frame_rate, num_frames=generated_frames,
            temporal_upscalings=temporal_upscalings, **kwargs,
        )
        multiplier = 2**temporal_upscalings
        logger.info("DFR tail buffer: decoded budget=%d, save=%d, discard=%d frames",
                    result.num_frames, result.num_frames - TAIL_BUFFER_FRAMES * multiplier,
                    TAIL_BUFFER_FRAMES * multiplier)
        return trim_decoded_output(
            result,
            num_frames=result.num_frames - TAIL_BUFFER_FRAMES * multiplier,
            fps=frame_rate * multiplier,
        )
