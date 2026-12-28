"""Build caption encoders and modality projections from split Phanmovie weights."""

import gc

import torch

from phanmovie_executor.models.caption_projection import CaptionProjection
from phanmovie_executor.models.text import CaptionEncoder


class SplitPromptEncoder:
    def __init__(self, paths, dtype, device, offload_mode):
        self.paths, self.dtype, self.device = paths, dtype, device
        self.offload = getattr(offload_mode, "value", offload_mode) in ("cpu", "disk")

    def _build_text_encoder(self):
        return CaptionEncoder.load(
            self.paths.text_encoder(), self.dtype, self.device, offload=self.offload
        )

    def _build_embeddings_processor(self):
        return CaptionProjection.load(
            self.paths.transformer(), self.paths.text_encoder(), self.dtype, self.device
        )

    def __call__(self, prompts, **_legacy_options):
        """Encode the supplied text unchanged, ignoring legacy enhancement options."""
        encoder = self._build_text_encoder()
        try:
            states = encoder.encode(prompts)
        finally:
            del encoder
            if self.offload:
                # Accelerate's hooked forward methods refer back to the modules.
                # Collect these cycles before loading the projection weights.
                gc.collect()
        projection = self._build_embeddings_processor()
        contexts = [
            projection.process_hidden_states(hidden, mask) for hidden, mask in states
        ]
        del projection, states
        if self.offload and torch.device(self.device).type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        return contexts


def prompt_encoder(paths, dtype, device, *, offload_mode="none", **_legacy_options):
    return SplitPromptEncoder(paths, dtype, device, offload_mode)
