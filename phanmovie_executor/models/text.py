"""Encode captions with the Gemma language model embedded in a 2.5 split checkpoint."""

import json

import torch
from safetensors import safe_open

from .loading import record_load


class CaptionEncoder:
    def __init__(self, model, tokenizer, bos, pad, device, length=1024):
        self.model, self.tokenizer = model, tokenizer
        self.bos, self.pad, self.length = bos, pad, length
        self.device = device

    @classmethod
    def load(cls, path, dtype, device, *, offload=False):
        from accelerate import init_empty_weights
        from tokenizers import Tokenizer
        from transformers.models.gemma4_unified.configuration_gemma4_unified import (
            Gemma4UnifiedConfig,
        )
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedTextModel,
        )

        storage = torch.device("cpu") if offload else device
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            config = json.loads(weights.metadata()["gemma_config"])
            if config["model_type"] != "gemma4_unified":
                raise ValueError(
                    f"Expected split Gemma 4 Unified weights, got {config['model_type']}"
                )
            lm_config = Gemma4UnifiedConfig.from_dict(config).text_config
            tokenizer = Tokenizer.from_buffer(
                weights.get_tensor("tokenizer_json").numpy().tobytes()
            )
            tokenizer.no_padding()
            tokenizer.enable_truncation(max_length=1024)
            with init_empty_weights(include_buffers=False):
                model = Gemma4UnifiedTextModel(lm_config)
            state = {
                k.removeprefix("model."): weights.get_tensor(k).to(
                    device=storage, dtype=dtype
                )
                for k in weights.keys()
                if k.startswith("model.")
            }
        model.load_state_dict(state, strict=True, assign=True)
        model.to(device=storage)
        if offload:
            from accelerate import cpu_offload

            cpu_offload(model, execution_device=device)
        record_load("GemmaTextEncoderConfigurator")
        return cls(
            model.eval(),
            tokenizer,
            lm_config.bos_token_id,
            lm_config.pad_token_id,
            device,
        )

    def encode(self, prompts):
        if not prompts:
            return []
        rows, masks = [], []
        for item in self.tokenizer.encode_batch([p.strip() for p in prompts]):
            tokens = item.ids
            if tokens[:1] != [self.bos]:
                tokens = ([self.bos] + tokens)[: self.length]
            pad = self.length - len(tokens)
            rows.append([self.pad] * pad + tokens)
            masks.append([0] * pad + [1] * len(tokens))
        device = self.device
        ids = torch.tensor(rows, device=device)
        mask = torch.tensor(masks, device=device)
        encoded = self.model(
            input_ids=ids, attention_mask=mask, output_hidden_states=True
        ).hidden_states
        return [
            (tuple(layer[i : i + 1] for layer in encoded), mask[i : i + 1])
            for i in range(len(rows))
        ]
