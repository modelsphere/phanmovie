from app.config import Settings
from scripts.check_models import checkpoints, main


def test_workflow_checkpoints(tmp_path):
    config = Settings(model_root=str(tmp_path), msr_lora="/weights/ref.safetensors")
    plain = dict(checkpoints(config, "ti2vid_two_stages"))
    assert "MSR_LORA" not in plain and "DFR_TRANSFORMER" not in plain
    assert plain["TRANSFORMER"] == str(tmp_path / config.transformer)
    ref = dict(checkpoints(config, "dfr_msr"))
    assert ref["MSR_LORA"] == config.msr_lora and "TRANSFORMER" not in ref
    assert "DFR_DETAILING_LORA" in ref and "DISTILLED_LORA" not in ref
    assert "TEMPORAL_UPSAMPLER" in dict(checkpoints(config, "dfr_high_quality", temporal=True))


def test_missing_empty_and_nonempty_files(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    config = Settings(model_root=str(tmp_path))
    monkeypatch.setattr("scripts.check_models.get_settings", lambda: config)
    monkeypatch.setattr("sys.argv", ["check_models", "--workflow", "ti2vid_two_stages"])
    assert main() == 1
    assert "missing PHANMOVIE_TEXT_ENCODER" in capsys.readouterr().out
    for _, filename in checkpoints(config, "ti2vid_two_stages"):
        path = Path(filename)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"fixture")
    assert main() == 0
    Path(config.transformer_path).write_bytes(b"")
    assert main() == 1
