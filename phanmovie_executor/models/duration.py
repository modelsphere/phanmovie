"""Predict a single shot's frame budget from its video and audio text embeddings."""

import json

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .loading import record_load


class DurationPredictor(nn.Module):
    def __init__(self, video_dim, audio_dim, query_count, width, heads, hidden):
        super().__init__()
        self.video_input_proj = nn.Linear(video_dim, width)
        self.audio_input_proj = nn.Linear(audio_dim, width)
        self.video_modality_emb = nn.Parameter(torch.empty(width))
        self.audio_modality_emb = nn.Parameter(torch.empty(width))
        self.query = nn.Parameter(torch.empty(query_count, width))
        self.pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp_hidden = nn.Linear(query_count * width, hidden)
        self.mlp_out = nn.Linear(hidden, 1)

    @classmethod
    def from_checkpoint(cls, path, dtype, device):
        if path is None:
            return None
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            state = {
                key.removeprefix("duration_head."): weights.get_tensor(key).to(
                    device=device, dtype=dtype
                )
                for key in weights.keys()
                if key.startswith("duration_head.")
            }
            if not state:
                return None
            config = json.loads((weights.metadata() or {}).get("config", "{}")).get(
                "duration_head", {}
            )

        state["query"] = state.pop("attention_pooler.query_tokens")
        for key in tuple(state):
            if key.startswith("attention_pooler.cross_attn."):
                state["pool." + key.removeprefix("attention_pooler.cross_attn.")] = (
                    state.pop(key)
                )
        with torch.device("meta"):
            net = cls(
                state["video_input_proj.weight"].shape[1],
                state["audio_input_proj.weight"].shape[1],
                *state["query"].shape,
                config.get("num_pooler_heads", 4),
                state["mlp_hidden.weight"].shape[0],
            )
        net.load_state_dict(state, strict=True, assign=True)
        record_load("DurationHeadConfigurator")
        return net.eval()

    def seconds(self, video_encoding, audio_encoding):
        groups = []
        if video_encoding is not None:
            groups.append(
                self.video_input_proj(video_encoding) + self.video_modality_emb
            )
        if audio_encoding is not None:
            groups.append(
                self.audio_input_proj(audio_encoding) + self.audio_modality_emb
            )
        if not groups:
            raise ValueError(
                "Duration prediction requires video or audio text embeddings"
            )
        tokens = torch.cat(groups, dim=1)
        pooled, _ = self.pool(
            self.query.expand(tokens.shape[0], -1, -1),
            tokens,
            tokens,
            need_weights=False,
        )
        hidden = F.gelu(self.mlp_hidden(pooled.flatten(1)), approximate="tanh")
        return self.mlp_out(hidden).flatten().exp()

    def forward(
        self,
        video_encoding,
        audio_encoding,
        *,
        frame_rate,
        min_seconds=1.0,
        max_seconds=20.0,
    ):
        prediction = self.seconds(video_encoding, audio_encoding)
        if prediction.numel() != 1:
            raise ValueError("Duration prediction expects one shot at a time")
        minimum, maximum = (
            round(min_seconds * frame_rate),
            round(max_seconds * frame_rate),
        )
        raw = min(maximum, max(minimum, round(prediction.item() * frame_rate)))
        if raw < 1:
            raise ValueError("Duration bounds must admit at least one frame")
        snapped = 1 + (raw - 1) // 8 * 8
        return min(maximum, snapped + 8) if snapped < minimum else snapped
