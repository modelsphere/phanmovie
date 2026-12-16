"""Project Gemma hidden states onto the video and audio caption token sequences."""

import json
import math
from typing import NamedTuple

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .loading import record_load


class CaptionContext(NamedTuple):
    video_encoding: torch.Tensor
    audio_encoding: torch.Tensor
    attention_mask: torch.Tensor


def _rotate(x, cosine, sine):
    left, right = x.chunk(2, dim=-1)
    return torch.cat(
        ((left * cosine).addcmul(right, -sine), (right * cosine).addcmul(left, sine)),
        dim=-1,
    )


class ConnectorLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.q_norm = nn.RMSNorm(width, eps=1e-6)
        self.k_norm = nn.RMSNorm(width, eps=1e-6)
        self.gate = nn.Linear(width, heads)
        self.out = nn.Linear(width, width)
        self.expand = nn.Linear(width, width * 4)
        self.contract = nn.Linear(width * 4, width)

    def forward(self, x, rotation, mask):
        def heads(tokens):
            return tokens.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        h = F.rms_norm(x, (x.shape[-1],), eps=1e-6)
        query = _rotate(heads(self.q_norm(self.query(h))), *rotation)
        key = _rotate(heads(self.k_norm(self.key(h))), *rotation)
        # Match the CUDA kernels used by the validated A100 runtime.
        priority = [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        with sdpa_kernel(priority, set_priority=True):
            values = F.scaled_dot_product_attention(
                query, key, heads(self.value(h)), attn_mask=mask
            )
        gated = values.transpose(1, 2) * (2 * self.gate(h).sigmoid()).unsqueeze(-1)
        x = x + self.out(gated.flatten(-2))
        h = F.rms_norm(x, (x.shape[-1],), eps=1e-6)
        return x + self.contract(F.gelu(self.expand(h), approximate="tanh"))


class Connector(nn.Module):
    def __init__(self, width, heads, depth, registers, max_position):
        super().__init__()
        self.heads = heads
        self.max_position = max_position
        self.layers = nn.ModuleList(ConnectorLayer(width, heads) for _ in range(depth))
        self.registers = nn.Parameter(torch.empty(registers, width))

    def forward(self, tokens, present):
        batch, length, width = tokens.shape
        # Padding sites are real keys after learned register substitution.
        pos = torch.arange(length, device=tokens.device)
        x = torch.where(
            present[:, :, None], tokens, self.registers[pos % len(self.registers)]
        )
        bands = np.power(10000.0, np.linspace(0.0, 1.0, width // 2)) * (math.pi / 2)
        omega = torch.as_tensor(bands, dtype=torch.float32, device=tokens.device)
        angle = ((pos.float() / self.max_position) * 2 - 1)[:, None] * omega
        angle = angle.view(length, self.heads, -1).transpose(0, 1)[None]
        rotation = angle.cos().to(x), angle.sin().to(x)
        mask = torch.zeros((batch, 1, 1, length), device=x.device, dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, rotation, mask)
        return F.rms_norm(x, (width,), eps=1e-6)


class CaptionProjection(nn.Module):
    def __init__(self, input_width, config):
        super().__init__()
        for name, prefix in (("video", ""), ("audio", "audio_")):

            def parameter(key):
                return config.get(
                    prefix + "connector_" + key, config["connector_" + key]
                )

            heads = parameter("num_attention_heads")
            width = heads * parameter("attention_head_dim")
            self.add_module(name + "_input", nn.Linear(input_width, width))
            self.add_module(
                name,
                Connector(
                    width,
                    heads,
                    parameter("num_layers"),
                    config["connector_num_learnable_registers"],
                    config["connector_positional_embedding_max_pos"][0],
                ),
            )

    @classmethod
    def load(cls, backbone, text, dtype, device):
        with (
            safe_open(str(text), framework="pt", device="cpu") as te,
            safe_open(str(backbone), framework="pt", device="cpu") as network,
        ):
            config = json.loads(network.metadata()["config"])["transformer"]
            prefix = "text_embedding_projection."
            width = te.get_slice(prefix + "video_aggregate_embed.weight").get_shape()[1]
            with torch.device("meta"):
                model = cls(width, config)
            state = {}
            for kind in ("video", "audio"):
                for field in ("weight", "bias"):
                    state[kind + "_input." + field] = te.get_tensor(
                        prefix + kind + "_aggregate_embed." + field
                    ).to(device, dtype)
                root = "model.diffusion_model." + kind + "_embeddings_connector."
                for key in network.keys():
                    if not key.startswith(root):
                        continue
                    dest = key[len(root) :].replace("learnable_registers", "registers")
                    dest = dest.replace("transformer_1d_blocks.", "layers.").replace(
                        "attn1.", ""
                    )
                    for raw, name in (
                        ("to_gate_logits", "gate"),
                        ("to_q", "query"),
                        ("to_k", "key"),
                        ("to_v", "value"),
                        ("to_out.0", "out"),
                        ("ff.net.0.proj", "expand"),
                        ("ff.net.2", "contract"),
                    ):
                        dest = dest.replace(raw, name)
                    state[kind + "." + dest] = network.get_tensor(key).to(device, dtype)
        model.load_state_dict(state, assign=True, strict=True)
        record_load("EmbeddingsProcessorConfigurator")
        return model.eval()

    def process_hidden_states(self, hidden, mask):
        layers = torch.stack(hidden, dim=-1)
        normed = layers * (layers.square().mean(2, keepdim=True) + 1e-6).rsqrt()
        features = normed.flatten(2).masked_fill(~mask.bool()[:, :, None], 0)
        order = torch.argsort(mask.to(torch.int32), descending=True, stable=True)
        active = mask.gather(1, order).bool()

        def project(projection, connector):
            x = projection(
                features * math.sqrt(projection.out_features / layers.shape[2])
            )
            return connector(x.gather(1, order[:, :, None].expand_as(x)), active)

        return CaptionContext(
            project(self.video_input, self.video),
            project(self.audio_input, self.audio),
            torch.ones_like(mask, dtype=torch.long),
        )
