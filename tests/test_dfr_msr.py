"""CPU tests for routing and preserving DFR conditions during MSR injection."""
from dataclasses import dataclass, field
from unittest import TestCase, mock

from phanmovie_executor.pipelines.dfr_msr.stage import ReferenceStage
from app.workflows.dfr_msr import DFRMSRParameters


@dataclass
class Spec:
    latent: object
    conditionings: list = field(default_factory=list)


@dataclass
class AV:
    video: object = None
    audio: object = None


class DFRMSRTests(TestCase):
    def test_discovery_and_reference_schema(self):
        from app.workflows import discover_workflows
        wf = discover_workflows()["dfr_msr"]
        self.assertIs(wf.parameters_class, DFRMSRParameters)
        p = DFRMSRParameters(prompt="x", image="/pic1", audio_ref1="/voice")
        self.assertEqual(p.reference_images, ["/pic1"])
        self.assertIsNone(p.msr_stage_2)
        for kwargs in ({"spatial_upscalings": 2}, {"temporal_upscalings": 1},
                       {"num_inference_steps": 30}, {"video_cfg": 3}):
            with self.assertRaises(ValueError):
                DFRMSRParameters(prompt="x", image="/pic1", **kwargs)
        with self.assertRaisesRegex(ValueError, "requires pic1"):
            DFRMSRParameters(prompt="x", background_image="/bg", audio_ref1="/voice")

    def test_adapter_keeps_keyframes_and_low_res_reference_without_mutation(self):
        raw = mock.Mock(return_value=("video-with-keyframes", "audio"))
        cb = mock.Mock()
        encode = mock.Mock(side_effect=lambda latent: [f"msr-{latent}"])
        adapter = ReferenceStage(raw, video_items=encode, audio_items=["voice"], callback=cb)
        video = Spec("half-res", ["generated-keyframes", "low-res-reference"])
        audio = Spec("target-audio", ["existing-audio-condition"])
        self.assertEqual(adapter(modalities=AV(video, audio), sigmas="schedule"),
                         ("video-with-keyframes", "audio"))
        passed = raw.call_args.kwargs["modalities"]
        self.assertEqual(passed.video.conditionings,
                         ["generated-keyframes", "low-res-reference", "msr-half-res"])
        self.assertEqual(passed.audio.conditionings, ["existing-audio-condition", "voice"])
        self.assertEqual(video.conditionings, ["generated-keyframes", "low-res-reference"])
        cb.assert_called_once()
        adapter(modalities=AV(Spec("full-res")))
        self.assertEqual(encode.call_args.args, ("full-res",))

    def test_default_detail_stage_passes_original_conditions(self):
        raw = mock.Mock()
        modalities = AV(Spec("full", ["detail", "keyframes"]))
        ReferenceStage(raw)(modalities=modalities)
        self.assertIs(raw.call_args.kwargs["modalities"].video, modalities.video)

    def test_routing_and_preprocessor(self):
        from phanmovie_executor.worker.cli_runner import build_argv, build_pipeline_payload
        from phanmovie_executor.worker.messages import JobMessage
        from phanmovie_service.preprocess import PREPROCESSORS
        msg = JobMessage(job_id="j", workflow_name="dfr_msr", parameters={
            "prompt": "x", "reference_images": ["/pic1"], "audio_ref1": "/voice",
        }, output_dir="/out", work_dir="/work")
        with mock.patch("phanmovie_executor.worker.cli_runner.materialise_input", side_effect=lambda p, work_dir: p):
            payload = build_pipeline_payload(msg, settings_snapshot={})
        self.assertEqual(payload["references"], [["/pic1", False]])
        self.assertEqual(payload["audio_paths"], [[1, "/voice"]])
        self.assertEqual(payload["workflow"], "dfr_msr")
        argv = build_argv(msg, settings_snapshot={}, request_path="/request.json")
        self.assertEqual(argv[1:3], ["-m", "phanmovie_executor.pipelines.msr.run"])
        self.assertEqual(PREPROCESSORS["dfr_msr"], "msr_llm_rewrite")
