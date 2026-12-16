"""Server-selected reference tab without removing either API workflow."""
import os
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from app.config import get_settings, reset_settings_cache


class ReferenceWorkflowTests(TestCase):
    def tearDown(self):
        reset_settings_cache()

    def test_env_choice_exposed_without_hiding_api_models(self):
        from app.server import create_app
        for selected in ('dfr_msr', 'msr_two_stages'):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as tmp:
                env = Path(tmp) / '.env'
                env.write_text('PHANMOVIE_REFERENCE_WORKFLOW=' + selected + '\n')
                with mock.patch.dict(os.environ, {
                    'PHANMOVIE_ENV_FILE': str(env), 'PHANMOVIE_API_TOKEN': 'test',
                    'PHANMOVIE_OUTPUT_DIR': tmp,
                }, clear=True):
                    reset_settings_cache()
                    app = create_app(start_workers=False)
                    response = app.test_client().get('/api/v3/contents/generations/config', headers={'Authorization': 'Bearer test'})
                    self.assertEqual(response.status_code, 200)
                    body = response.get_json()
                    self.assertEqual(body['console_reference_workflow'], selected)
                    self.assertTrue({'dfr_msr', 'msr_two_stages'} <= {m['id'] for m in body['data']})

    def test_default_and_invalid_choice(self):
        with mock.patch.dict(os.environ, {'PHANMOVIE_ENV_FILE': '/nonexistent'}, clear=True):
            self.assertEqual(get_settings(reload=True).reference_workflow, 'dfr_msr')
        for bad in ('msr', 'unknown', ''):
            with self.subTest(value=bad), mock.patch.dict(os.environ, {
                'PHANMOVIE_ENV_FILE': '/nonexistent', 'PHANMOVIE_REFERENCE_WORKFLOW': bad,
            }, clear=True):
                with self.assertRaisesRegex(ValueError, 'PHANMOVIE_REFERENCE_WORKFLOW'):
                    get_settings(reload=True)
