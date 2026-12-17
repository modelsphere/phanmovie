"""Resident BF16 adapter factors for one immutable LTX transformer."""

from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.utils import parametrize


class _WeightWithLoRA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factors = ()

    def forward(self, weight):
        # Match LTX's BF16 fuse rule and rounding order. Keep one original
        # backbone on the GPU; only the current layer needs a full-size delta.
        delta = None
        for down, up, strength in self.factors:
            if up.device != weight.device:
                up, down = up.to(weight.device), down.to(weight.device)
            product = (up if strength == 1 else up * strength) @ down
            delta = product if delta is None else delta + product
        return weight if delta is None else weight + delta


class ResidentLoRAs:
    def __init__(self, transformer):
        self.targets = dict(transformer.velocity_model.named_modules())
        self.weights = {}
        self.files = {}
        self.selections = {}

    def _load(self, path):
        if path in self.files:
            return self.files[path]
        tensors = {}
        with safe_open(path, framework="pt", device="cpu") as file:
            keys = set(file.keys())
            for key in sorted(keys):
                if not key.endswith(".lora_A.weight"):
                    continue
                prefix = key.removesuffix(".lora_A.weight")
                layer = self.targets.get(prefix.removeprefix("diffusion_model."))
                if layer is None:
                    continue
                down = file.get_tensor(key)
                up = file.get_tensor(prefix + ".lora_B.weight")
                if (
                    not isinstance(layer, torch.nn.Linear)
                    or down.ndim != 2
                    or up.ndim != 2
                    or (layer.in_features, layer.out_features, up.shape[1])
                    != (down.shape[1], up.shape[0], down.shape[0])
                ):
                    raise ValueError(f"unsupported LoRA shape in {Path(path).name}: {prefix}")
                if layer not in self.weights:
                    unit = _WeightWithLoRA()
                    parametrize.register_parametrization(layer, "weight", unit, unsafe=True)
                    self.weights[layer] = unit
                weight = layer.parametrizations.weight.original
                tensors[layer] = (down.to(weight), up.to(weight))
        if not tensors:
            raise ValueError(f"no applicable transformer factors in {path}")
        self.files[path] = tensors
        return tensors

    def prepare(self, entries):
        key = tuple(entries)
        if key not in self.selections:
            selection = {}
            for path, strength in key:
                for layer, (down, up) in self._load(path).items():
                    selection.setdefault(self.weights[layer], []).append((down, up, strength))
            self.selections[key] = selection
        return self.selections[key]

    def fuse(self, entries):
        selection = self.prepare(entries)
        with self.activate(selection):
            for layer in self.weights:
                parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)

    @staticmethod
    @contextmanager
    def activate(selection):
        try:
            for unit, factors in selection.items():
                unit.factors = factors
            yield
        finally:
            for unit in selection:
                unit.factors = ()
