"""CPU-only tests for the ``dfr_high_quality`` workflow.

The workflow itself is declarative — generation happens in
``phanmovie_executor.worker.cli_runner`` → ``python3 -m ltx_pipelines.dfr_pipeline`` — so the
things worth pinning are (a) the request schema in
``app/workflows/dfr_high_quality.py`` and (b) the exact argv the worker
builds. Both run without torch.

    python3 -m unittest tests.test_dfr_workflow -v
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _snapshot(**overrides):
    snap = {
        "dfr_transformer_path": "/models/distilled.safetensors",
        "dfr_detailing_lora_path": "/models/detailing.safetensors",
        "text_encoder_path": "/models/text-encoder",
        "video_vae_path": "/models/video-vae",
        "audio_vae_path": "/models/audio-vae",
        "spatial_upsampler_path": "/models/spatial-upsampler.safetensors",
        "temporal_upsampler_path": "/models/temporal-upsampler.safetensors",
        "duration_head_path": None,
        "style_lora_path": "/models/style.safetensors",
        "style_lora_strength": 0.85,
    }
    snap.update(overrides)
    return snap


def _msg(**params):
    from phanmovie_executor.worker.messages import JobMessage

    base = {"prompt": "a cat", "height": 640, "width": 1152, "seconds": 5.0}
    base.update(params)
    return JobMessage(
        job_id="job1",
        workflow_name="dfr_high_quality",
        parameters=base,
        output_dir="/tmp/out",
        work_dir="/tmp/work",
    )


class DFRArgvTests(unittest.TestCase):
    def test_core_flags_and_style_lora(self):
        from phanmovie_executor.worker.cli_runner import build_cli_argv

        argv = build_cli_argv(_msg(), settings_snapshot=_snapshot())
        self.assertEqual(argv[1:3], ["-m", "phanmovie_executor.pipelines.dfr.run"])

        def value(flag):
            return argv[argv.index(flag) + 1]

        self.assertEqual(value("--transformer-path"), "/models/distilled.safetensors")
        self.assertEqual(value("--detailing-lora"), "/models/detailing.safetensors")
        self.assertEqual(value("--spatial-upsampler-path"), "/models/spatial-upsampler.safetensors")
        # The server-configured style LoRA must be mounted on both DFR stages.
        i = argv.index("--lora")
        self.assertEqual(argv[i + 1 : i + 3], ["/models/style.safetensors", "0.85"])
        # 5 s at 24 fps -> 121 frames (8k+1 grid).
        self.assertEqual(value("--num-frames"), "121")
        self.assertEqual(value("--spatial-upscalings"), "1")
        self.assertEqual(value("--temporal-upscalings"), "0")
        self.assertNotIn("--temporal-upsampler-path", argv)
        # Distilled DFR parser rejects the dev-mode flags outright.
        for flag in ("--distilled-lora", "--negative-prompt", "--num-inference-steps"):
            self.assertNotIn(flag, argv)

    def test_multiple_style_loras_each_get_a_lora_flag(self):
        from phanmovie_executor.worker.cli_runner import build_cli_argv

        snap = _snapshot(style_lora_path="/models/a.safetensors:0.5, /models/b.safetensors:0.7,/models/c.safetensors")
        for workflow in ("dfr_high_quality", "ti2vid_two_stages"):
            msg = _msg()
            msg.workflow_name = workflow
            argv = build_cli_argv(msg, settings_snapshot={**snap, "transformer_path": "/m/Z"})
            pairs = [argv[i + 1 : i + 3] for i, a in enumerate(argv) if a == "--lora"]
            self.assertEqual(pairs, [
                ["/models/a.safetensors", "0.5"],
                ["/models/b.safetensors", "0.7"],
                ["/models/c.safetensors", "0.85"],  # falls back to style_lora_strength
            ])
        argv = build_cli_argv(_msg(), settings_snapshot=_snapshot(style_lora_path=""))
        self.assertNotIn("--lora", argv)

    def test_temporal_upscaling_requires_upsampler(self):
        from phanmovie_executor.worker.cli_runner import build_cli_argv

        argv = build_cli_argv(
            _msg(temporal_upscalings=2), settings_snapshot=_snapshot(),
        )
        self.assertEqual(argv[argv.index("--temporal-upscalings") + 1], "2")
        self.assertEqual(
            argv[argv.index("--temporal-upsampler-path") + 1],
            "/models/temporal-upsampler.safetensors",
        )

        with self.assertRaisesRegex(ValueError, "temporal_upscalings > 0"):
            build_cli_argv(
                _msg(temporal_upscalings=1),
                settings_snapshot=_snapshot(temporal_upsampler_path=None),
            )

    def test_image_uses_replace_binding(self):
        from phanmovie_executor.worker.cli_runner import build_cli_argv

        argv = build_cli_argv(
            _msg(image="/tmp/start.png", image_strength=0.75),
            settings_snapshot=_snapshot(),
        )
        i = argv.index("--image")
        self.assertEqual(argv[i + 1 : i + 5], ["/tmp/start.png", "0", "0.75", "replace"])


class DFRParametersTests(unittest.TestCase):
    def _validate(self, **overrides):
        from app.workflows.dfr_high_quality import DFRParameters

        base = {"prompt": "x", "height": 640, "width": 1152}
        base.update(overrides)
        return DFRParameters.model_validate(base)

    def test_defaults(self):
        params = self._validate()
        self.assertEqual(params.spatial_upscalings, 1)
        self.assertEqual(params.temporal_upscalings, 0)

    def test_spatial_two_needs_128_divisible(self):
        self.assertEqual(self._validate(spatial_upscalings=2).spatial_upscalings, 2)
        with self.assertRaisesRegex(ValueError, "divisible by 128"):
            # 720p is only 64-divisible.
            self._validate(height=704, width=1280, spatial_upscalings=2)

    def test_choice_ranges(self):
        for bad in (0, 3):
            with self.assertRaises(ValueError):
                self._validate(spatial_upscalings=bad)
        for bad in (-1, 3):
            with self.assertRaises(ValueError):
                self._validate(temporal_upscalings=bad)

    def test_workflow_is_discovered_and_preprocessed(self):
        from phanmovie_service.preprocess import PREPROCESSORS
        from app.workflows import discover_workflows
        from app.workflows.dfr_high_quality import DFRParameters

        workflow = discover_workflows()["dfr_high_quality"]
        self.assertEqual(workflow.display_name, "提示词生成")
        self.assertIs(workflow.parameters_class, DFRParameters)
        self.assertEqual(PREPROCESSORS.get("dfr_high_quality"), "llm_rewrite")


if __name__ == "__main__":
    unittest.main()
