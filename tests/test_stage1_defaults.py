"""Environment -> API task snapshot -> upstream CLI guider defaults."""
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
from unittest import TestCase, mock

from app.config import Settings, get_settings, reset_settings_cache


class Stage1DefaultTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = Path(self.tmp.name) / '.env'
        env.write_text('STAGE1_VIDEO_CFG=4.5\nSTAGE1_VIDEO_STG=0\nSTAGE1_AUDIO_CFG=6.5\n')
        patcher = mock.patch.dict(os.environ, {
            'PHANMOVIE_ENV_FILE': str(env), 'PHANMOVIE_OUTPUT_DIR': self.tmp.name,
        }, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        reset_settings_cache()
        self.addCleanup(reset_settings_cache)

    def test_dotenv_values_and_process_environment_precedence(self):
        self.assertEqual(get_settings().stage1_guider_defaults(),
                         {'video_cfg': 4.5, 'video_stg': 0, 'audio_cfg': 6.5})
        with mock.patch.dict(os.environ, {'STAGE1_AUDIO_CFG': '0'}):
            self.assertEqual(get_settings(reload=True).stage1_audio_cfg, 0)
        self.assertEqual(Settings().stage1_guider_defaults(),
                         {'video_cfg': 3, 'video_stg': 1, 'audio_cfg': 7})

    def test_invalid_env_fails_before_workers_start(self):
        for name in ('STAGE1_VIDEO_CFG', 'STAGE1_VIDEO_STG', 'STAGE1_AUDIO_CFG'):
            for value in ('nan', 'inf', '-1', 'bad'):
                with self.subTest(name=name, value=value), mock.patch.dict(os.environ, {name: value}):
                    with self.assertRaisesRegex(ValueError, name):
                        get_settings(reload=True)

    def test_v3_config_task_and_cli_use_the_same_defaults(self):
        from app.server import create_app
        from phanmovie_executor.worker.cli_runner import _build_ti2vid_argv
        from phanmovie_executor.worker.messages import JobMessage

        os.environ['PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT'] = 'true'
        app = create_app(start_workers=False)
        client = app.test_client()
        submitted, jobs = threading.Event(), []

        def submit(job):
            jobs.append(job)
            submitted.set()

        app.extensions['supervisor_fn'] = lambda: SimpleNamespace(submit=submit)
        expected = get_settings().stage1_guider_defaults()
        config = client.get('/api/v3/contents/generations/config').json
        for key, value in expected.items():
            self.assertEqual(config['console_advanced_defaults']['ti2vid_two_stages'][key], value)
        for overrides in ({}, {key: 0 for key in expected}, {key: None for key in expected}):
            with self.subTest(overrides=overrides):
                submitted.clear()
                response = client.post('/api/v3/contents/generations/tasks', json={
                    'model': 'phan-m1', 'content': [{'type': 'text', 'text': 'a cat'}],
                    'parameters': {'preprocess_prompt': False, **overrides},
                })
                self.assertEqual(response.status_code, 200, response.json)
                self.assertTrue(submitted.wait(2))
                job = jobs[-1]
                values = {key: overrides.get(key) if overrides.get(key) is not None else value
                          for key, value in expected.items()}
                self.assertIsNone(job.parameters["audio_stg"])
                for key, value in values.items():
                    self.assertEqual(job.parameters[key], value)
                msg = JobMessage(job.id, job.workflow_name, job.parameters, job.output_dir, job.work_dir)
                argv = _build_ti2vid_argv(msg, entrypoint='ltx_pipelines.ti2vid_two_stages',
                                        settings_snapshot={
                                            'transformer_path': '/dev', 'text_encoder_path': '/text',
                                            'video_vae_path': '/video', 'audio_vae_path': '/audio',
                                        })
                self.assertNotIn("--audio-stg-guidance-scale", argv)
                for key, flag in {
                    'video_cfg': '--video-cfg-guidance-scale',
                    'video_stg': '--video-stg-guidance-scale',
                    'audio_cfg': '--audio-cfg-guidance-scale',
                }.items():
                    self.assertEqual(float(argv[argv.index(flag) + 1]), values[key])

    def test_msr_and_dfr_keep_their_own_guidance(self):
        from phanmovie_service.api.v3 import parse_request, console_advanced_defaults

        settings = get_settings()
        msr = console_advanced_defaults(settings)['msr_two_stages']
        self.assertEqual(msr['video_cfg'], 3)
        self.assertNotIn('video_stg', msr)
        self.assertEqual(msr['audio_cfg'], 7)
        _, params, _, _ = parse_request({
            'model': 'phan-m1', 'workflow': 'dfr_high_quality',
            'content': [{'type': 'text', 'text': 'a cat'}],
        }, settings)
        for key in settings.stage1_guider_defaults():
            self.assertNotIn(key, params)
