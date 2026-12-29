"""Legacy enhancement options must not change the text sent to the Executor."""

from importlib.util import find_spec
from unittest import TestCase, mock, skipUnless


class WorkerPromptTests(TestCase):
    def test_queued_job_cannot_enable_enhancement(self):
        from app.config import Settings
        from app.recipe import settings_snapshot
        from phanmovie_executor.worker.cli_runner import build_cli_argv
        from phanmovie_executor.worker.messages import JobMessage

        settings = settings_snapshot(Settings())
        params = dict(prompt="原始提示词", width=640, height=384, enhance_prompt=True)
        for workflow in ("ti2vid_two_stages", "dfr_high_quality"):
            with self.subTest(workflow=workflow):
                msg = JobMessage("vid_test", workflow, params, "/out", "/scratch")
                argv = build_cli_argv(msg, settings_snapshot=settings)
                self.assertNotIn("--enhance-prompt", argv)
                self.assertEqual(argv[argv.index("--prompt") + 1], params["prompt"])


@skipUnless(find_spec("torch") and find_spec("safetensors"), "requires Executor tensor dependencies")
class ExecutorPromptTests(TestCase):
    def test_single_and_paired_prompts_are_encoded_unchanged(self):
        from phanmovie_executor.pipelines import prompts

        with mock.patch.object(prompts.CaptionEncoder, "load") as gemma, \
                mock.patch.object(prompts.CaptionProjection, "load") as projection:
            encode = gemma.return_value.encode
            encode.side_effect = lambda texts: [(text, "mask") for text in texts]
            projection.return_value.process_hidden_states.side_effect = lambda hidden, mask: hidden
            encoder = prompts.prompt_encoder(mock.Mock(), None, "cpu", prompt_enhancer_gemma_root="/unused")
            for texts in (["镜头前推"], ["Image1 waves", "blurry"]):
                for options in ({}, {"enhance_first_prompt": True}):
                    with self.subTest(texts=texts, options=options):
                        self.assertEqual(encoder(texts.copy(), **options), texts)
                        encode.assert_called_with(texts)

    def test_msr_request_ignores_legacy_flag(self):
        from phanmovie_executor.pipelines.msr.run import build_request

        payload = {
            "parameters": dict(prompt="Image1 waves", height=384, width=640, seed=1),
            "references": [["/image.png", False]], "audio_paths": [],
        }
        settings = dict(num_inference_steps=30, reference_frames=33, stage_2_sigmas=[0.9, 0.0])
        expected = build_request(payload, settings)
        payload["parameters"]["enhance_prompt"] = True
        self.assertEqual(build_request(payload, settings), expected)
