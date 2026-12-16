from types import SimpleNamespace

import pytest


def test_resident_styles_share_factors_and_restore_base_weight(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from phanmovie_executor.pipelines.resident_loras import ResidentLoRAs

    generator = torch.Generator().manual_seed(42)
    down = torch.randn(2, 4, generator=generator, dtype=torch.bfloat16)
    up = torch.randn(3, 2, generator=generator, dtype=torch.bfloat16)
    layer = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    path = str(tmp_path / "style.safetensors")
    save_file({"diffusion_model.0.lora_A.weight": down, "diffusion_model.0.lora_B.weight": up}, path)
    base = layer.weight.detach().clone()
    bank = ResidentLoRAs(SimpleNamespace(velocity_model=torch.nn.Sequential(layer)))
    full = bank.prepare([(path, 1)])
    (tmp_path / "style.safetensors").unlink()
    soft = bank.prepare([(path, 0.4)])
    both = bank.prepare([(path, 1), (path, 0.4)])
    delta, soft_delta = up @ down, (up * 0.4) @ down
    for selection, expected in (
        (full, base + delta),
        (soft, base + soft_delta),
        (both, base + (delta + soft_delta)),
        (bank.prepare([]), base),
    ):
        with bank.activate(selection):
            assert torch.equal(layer.weight, expected)
        assert torch.equal(layer.weight, base)


def test_spatial_only_epilogue_has_one_complete_window():
    pytest.importorskip("triton")
    stages = pytest.importorskip("phanmovie_executor.pipelines.dfr.refinement")
    assert list(stages._windows([], 0, 33, 8)) == [(0, 32)]
    assert list(stages._windows([16, 32], 1, 33, 8)) == [(0, 16), (16, 32)]
