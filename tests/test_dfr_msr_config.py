"""DFR+MSR server default must survive schema serialization and worker handoff."""
import os
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from app.config import get_settings, reset_settings_cache
from phanmovie_executor.pipelines.msr.run import resolve_msr_stage_2
from app.workflows.dfr_msr import DFRMSRParameters


class DFRMSRConfigTests(TestCase):
    def tearDown(self):
        reset_settings_cache()

    def test_env_file_and_snapshot(self):
        from phanmovie_executor.supervisor import _settings_snapshot
        for raw, expected in [("true", 1.0), ("1", 1.0), ("YES", 1.0), ("on", 1.0),
                              ("false", 0.0), ("0", 0.0), ("no", 0.0), ("OFF", 0.0),
                              ("0.25", 0.25), ("0.8", 0.8)]:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                env = Path(tmp) / '.env'
                env.write_text(f'PHANMOVIE_DFR_MSR_STAGE_2={raw}\n')
                with mock.patch.dict(os.environ, {'PHANMOVIE_ENV_FILE': str(env)}, clear=True):
                    settings = get_settings(reload=True)
                    snapshot = _settings_snapshot(settings)
                self.assertEqual(snapshot['dfr_msr_stage_2'], expected)
                params = DFRMSRParameters(prompt='x', reference_images=['/pic1']).model_dump()
                self.assertEqual(resolve_msr_stage_2(params, snapshot), expected)

    def test_request_overrides_including_explicit_false(self):
        for override in (True, False, 0.0, 0.3, 1.0):
            params = DFRMSRParameters(prompt='x', reference_images=['/pic1'],
                                      msr_stage_2=override).model_dump()
            self.assertEqual(resolve_msr_stage_2(params, {'dfr_msr_stage_2': not override}), override)
        self.assertTrue(resolve_msr_stage_2({'msr_stage_2': None}, {'dfr_msr_stage_2': True}))
        self.assertFalse(resolve_msr_stage_2({}, {}))

    def test_process_environment_overrides_file_and_rejects_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / '.env'
            env.write_text('PHANMOVIE_DFR_MSR_STAGE_2=true\n')
            with mock.patch.dict(os.environ, {'PHANMOVIE_ENV_FILE': str(env),
                                             'PHANMOVIE_DFR_MSR_STAGE_2': 'false'}, clear=True):
                self.assertFalse(get_settings(reload=True).dfr_msr_stage_2)
            with mock.patch.dict(os.environ, {'PHANMOVIE_ENV_FILE': str(env),
                                             'PHANMOVIE_DFR_MSR_STAGE_2': 'typo'}, clear=True):
                with self.assertRaisesRegex(ValueError, 'PHANMOVIE_DFR_MSR_STAGE_2'):
                    get_settings(reload=True)

    def test_rejects_out_of_range_and_nonfinite_strengths(self):
        from app.config import parse_unit_strength
        for bad in (-0.1, 1.01, float("nan"), float("inf"), "-inf", "typo"):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    parse_unit_strength(bad)
                with self.assertRaises(ValueError):
                    resolve_msr_stage_2({"msr_stage_2": bad}, {})
                with self.assertRaises(ValueError):
                    DFRMSRParameters(prompt="x", reference_images=["/pic1"], msr_stage_2=bad)

    def test_image_strength_is_fixed_at_request_validation(self):
        from app.workflows.msr_two_stages import MSRParameters

        for schema in (MSRParameters, DFRMSRParameters):
            for strength in (-1, 0, 0.3, 1, 2):
                with self.subTest(schema=schema, strength=strength):
                    params = schema(prompt="x", reference_images=["/pic1"],
                                    reference_strength=strength, audio_reference_strength=0.6)
                    self.assertEqual(params.model_dump()["reference_strength"], 1.0)
                    self.assertEqual(params.audio_reference_strength, 0.6)

    def test_stage_2_strength_scales_only_audio_without_mutating_stage_1(self):
        from dataclasses import dataclass
        from phanmovie_executor.pipelines.dfr_msr.stage import stage_2_reference_request

        @dataclass(frozen=True)
        class Request:
            reference_strength: float = 1.0
            audio_reference_strength: float = 0.6
            seed: int = 42

        req = Request()
        detail = stage_2_reference_request(req, 0.5)
        self.assertEqual(detail.reference_strength, 1.0)
        self.assertEqual(detail.audio_reference_strength, 0.3)
        self.assertEqual(detail.seed, 42)
        self.assertEqual(req, Request())
        self.assertEqual(stage_2_reference_request(req, 1), req)
        disabled = stage_2_reference_request(req, 0)
        self.assertEqual(disabled.reference_strength, 0)
        self.assertEqual(disabled.audio_reference_strength, 0)
