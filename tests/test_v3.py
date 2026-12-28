"""V3 wire-protocol tests with native jobs and a stub GPU supervisor."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest import TestCase, mock

from PIL import Image

from app.config import get_settings, reset_settings_cache
from app.cluster.request_archive import archive_dir, clean_request_archives
from app.server import create_app
from phanmovie_executor.worker.cli_runner import settings_for_job

BASE = '/api/v3/contents/generations/tasks'


def first_frame(size=(320, 640), raw=False, role='first_frame'):
    image = BytesIO()
    Image.new('RGB', size, 'red').save(image, format='PNG')
    value = base64.b64encode(image.getvalue()).decode()
    return {'type': 'image_url', 'role': role,
            'image_url': {'url': value if raw else 'data:image/png;base64,' + value}}


def last_frame(size=(320, 640)):
    return first_frame(size, role='last_frame')


def reference_png(index=1):
    """Use distinct inlined images so reference remapping can be checked by content."""
    return first_frame((index + 4, 4), raw=True, role='reference_image')['image_url']['url']


def png_bytes(index):
    return base64.b64decode(reference_png(index))


class V3Tests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {
            'PHANMOVIE_ENV_FILE': '/nonexistent', 'PHANMOVIE_API_TOKEN': 'test',
            'PHANMOVIE_OUTPUT_DIR': self.tmp.name,
            'PHANMOVIE_REFERENCE_WORKFLOW': 'msr_two_stages',
            'PHANMOVIE_STYLE_LORA_MAP': '{"custom":"/models/custom.safetensors"}',
        }, clear=True)
        self.env.start()
        reset_settings_cache()
        self.app = create_app(start_workers=False)
        self.client = self.app.test_client()
        self.headers = {}
        self.submitted = threading.Event()
        self.captured = []

        def submit(job):
            self.captured.append(job)
            self.submitted.set()

        self.app.extensions['supervisor_fn'] = lambda: SimpleNamespace(submit=submit)
        self.enhance = mock.patch('phanmovie_service.preprocess.run_for_job',
                                  side_effect=lambda workflow, prompt, *a, **kw: (prompt, {}))
        self.enhance_mock = self.enhance.start()

    def tearDown(self):
        self.enhance.stop()
        self.env.stop()
        reset_settings_cache()
        self.tmp.cleanup()

    def body(self, **kwargs):
        value = {'model': 'phan-m1', 'content': [{'type': 'text', 'text': 'a cat'}]}
        value.update(kwargs)
        return value

    def post(self, body):
        return self.client.post(BASE, json=body, headers=self.headers)

    def wait_for_failure(self, task_id):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            result = self.client.get(BASE + '/' + task_id, headers=self.headers)
            self.assertEqual(result.status_code, 200)
            if result.json['status'] == 'failed':
                return result.json
            time.sleep(0.01)
        self.fail('Task did not report failure')

    def test_text_submit_status_success_and_public_download(self):
        response = self.post(self.body(seed=42, fps=30))
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body['workflow_type'], 'T2V')
        self.assertEqual(body['task_id'], body['id'])
        self.assertNotIn('msr_version', body)
        self.assertEqual(body['model'], 'phan-m1')
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[0]
        self.assertEqual(job.workflow_name, 'ti2vid_two_stages')
        self.assertEqual(body['workflow'], 'ti2vid_two_stages')
        self.assertNotIn('spatial_upscalings', job.parameters)
        self.assertNotIn('temporal_upscalings', job.parameters)
        self.assertEqual(job.parameters['seed'], 42)
        self.assertEqual(job.parameters['seconds'], 5)
        store = self.app.extensions['job_store']
        url = BASE + '/' + job.id
        self.assertEqual(self.client.get(url).status_code, 200)
        queued = self.client.get(url, headers=self.headers).json
        self.assertEqual((queued['status'], queued['metadata']['stage'], queued['framespersecond']),
                         ('queued', 'queued', 30))
        store.mark_in_progress(job.id, 0)
        for reported in (None, 'stage_1', 'stage_2', 'decode', 'validating'):
            store.set_stage(job.id, reported)
            running = self.client.get(url, headers=self.headers).json
            self.assertEqual((running['status'], running['metadata']['stage'], running['framespersecond']),
                             ('running', reported or 'stage_0', 30))
        output = Path(self.tmp.name) / (job.id + '.mp4')
        output.write_bytes(b'fake-video')
        store.mark_completed(job.id, {'video_path': str(output)})
        result = self.client.get(url, headers=self.headers).json
        self.assertEqual(result['status'], 'succeeded')
        self.assertEqual(result['metadata']['stage'], 'succeeded')
        self.assertEqual(result['framespersecond'], 30)
        self.assertEqual(result['model'], 'phan-m1')
        self.assertEqual(result['url'], result['content']['video_url'])
        self.assertEqual(result['url'], 'http://localhost/download/output/' + job.id + '.mp4')
        self.assertEqual(result['usage'], {'completion_tokens': 1, 'total_tokens': 1})
        with self.client.get(result['url']) as download:
            self.assertEqual(download.status_code, 200)
            self.assertEqual(download.mimetype, 'video/mp4')
            self.assertEqual(download.data, b'fake-video')
        with self.client.get(result['url'], headers={'Range': 'bytes=0-3'}) as partial:
            self.assertEqual(partial.status_code, 206)
            self.assertEqual(partial.data, b'fake')
            self.assertEqual(partial.headers['Content-Range'], 'bytes 0-3/10')
        self.assertEqual(self.client.get('/download/output/_/' + job.id + '.mp4').status_code, 404)
        self.assertEqual(self.client.get('/download/input/_/' + job.id + '.mp4').status_code, 404)
        self.assertEqual(self.client.get('/download/output/_/../config.py').status_code, 404)

    def test_prompt_trace_returns_rewrite_only_to_submitting_client(self):
        self.enhance_mock.side_effect = lambda *args, **kwargs: ('A cat sleeps on a bench.', {})
        trace = {'X-Phanmovie-Prompt-Trace': 'trace-for-this-test'}
        created = self.client.post(BASE, json=self.body(), headers=trace)
        self.assertEqual(created.status_code, 200)
        self.assertTrue(self.submitted.wait(2))
        task_id = created.json['id']
        url = BASE + '/' + task_id
        for headers in ({}, {'X-Phanmovie-Prompt-Trace': 'other-trace'}):
            self.assertNotIn('prompt_preprocess', self.client.get(url, headers=headers).json['metadata'])
        result = self.client.get(url, headers=trace)
        self.assertTrue(result.cache_control.no_store)
        self.assertEqual(result.json['metadata']['prompt_preprocess'], {
            'enhanced_prompt': 'A cat sleeps on a bench.', 'enhancement_fallback': False,
        })
        store = self.app.extensions['job_store']
        store.set_request_metadata(task_id, {'prompt_preprocess': {
            'enhancement_fallback': True, 'enhanced_prompt': '', 'enhancement_error': 'private error',
        }})
        self.assertEqual(self.client.get(url, headers=trace).json['metadata']['prompt_preprocess'], {
            'enhanced_prompt': None, 'enhancement_fallback': True,
        })
        self.submitted.clear()
        legacy = self.post(self.body()).json['id']
        self.assertTrue(self.submitted.wait(2))
        self.assertNotIn('prompt_preprocess', self.client.get(BASE + '/' + legacy, headers=trace).json['metadata'])

    def test_disabled_archive_processes_media_without_creating_a_long_term_copy(self):
        os.environ['PHANMOVIE_ARCHIVE_REQUESTS'] = 'false'
        reset_settings_cache()
        self.app = create_app(start_workers=False)
        def submit(job):
            self.captured.append(job)
            self.submitted.set()

        self.app.extensions['supervisor_fn'] = lambda: SimpleNamespace(submit=submit)
        self.client = self.app.test_client()
        response = self.post(self.body(content=[{'type': 'text', 'text': 'A cat'}, first_frame()]))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        self.assertTrue(Path(job.parameters['image']).is_file())
        self.assertFalse(archive_dir(job).exists())
        store = self.app.extensions['job_store']
        store.mark_completed(job.id, {})
        store.reap_expired(job.expires_at + 1)
        self.assertFalse(Path(job.work_dir).exists())
        self.assertFalse(archive_dir(job).exists())

    def test_original_frames_and_raw_text_outlive_task_and_video_by_default(self):
        self.enhance_mock.side_effect = lambda *a, **kw: ('rewritten prompt', {})
        blob = BytesIO()
        Image.new('RGB', (160, 90)).save(blob, format='JPEG')
        first = base64.b64encode(blob.getvalue()).decode()
        last = last_frame()
        texts = ['  @图片1  ', 'second line\n']
        response = self.post(self.body(content=[
            {'type': 'text', 'text': texts[0]},
            {'type': 'image_url', 'role': 'first_frame', 'image_url': first},
            {'type': 'text', 'text': texts[1]}, last,
        ]))
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        archive = archive_dir(job)
        record = json.loads((archive / 'request.json').read_text())
        self.assertEqual(record['text'], texts)
        self.assertEqual([i['role'] for i in record['images']], ['first_frame', 'last_frame'])
        self.assertEqual((archive / record['images'][0]['file']).read_bytes(), blob.getvalue())
        self.assertEqual((archive / record['images'][1]['file']).read_bytes(),
                         base64.b64decode(last['image_url']['url'].split(',')[1]))
        store = self.app.extensions['job_store']
        movie = Path(self.tmp.name) / (job.id + '.mp4')
        movie.write_bytes(b'video')
        store.mark_completed(job.id, {'video_path': str(movie)})
        store.reap_expired(job.expires_at + 1)
        self.assertIsNone(store.get(job.id))
        self.assertFalse(movie.exists())
        self.assertFalse(Path(job.work_dir).exists())
        self.assertTrue((archive / record['images'][0]['file']).exists())
        clean_request_archives(job.output_dir, job.requested_at + 30 * 86400)
        self.assertEqual(json.loads((archive / 'rewrite.json').read_text())['enhanced_prompt'], 'rewritten prompt')
        clean_request_archives(job.output_dir, job.requested_at + 31 * 86400)
        self.assertFalse(archive.exists())

    def test_download_url_keeps_public_host_scheme_and_proxy_prefix(self):
        response = self.post(self.body(parameters={'preprocess_prompt': False}))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        store = self.app.extensions['job_store']
        store.mark_in_progress(job.id, 0)
        output = Path(self.tmp.name) / (job.id + '.mp4')
        output.write_bytes(b'proxied-video')
        store.mark_completed(job.id, {'video_path': str(output)})
        headers = {'X-Forwarded-Prefix': '/media',
                   'X-Forwarded-Host': 'public.example.com', 'X-Forwarded-Proto': 'https'}
        status = self.client.get('/media' + BASE + '/' + job.id, headers=headers)
        expected = 'https://public.example.com/media/download/output/' + job.id + '.mp4'
        self.assertEqual(status.json['url'], expected)
        self.assertEqual(status.json['content']['video_url'], expected)
        with self.client.get(expected, headers=headers) as video:
            self.assertEqual(video.status_code, 200)
            self.assertEqual(video.data, b'proxied-video')

    def test_public_base_url_overrides_request_for_existing_task(self):
        store = self.app.extensions['job_store']
        job = store.create(workflow_name='ti2vid_two_stages', parameters={}, output_root=self.tmp.name)
        output = Path(self.tmp.name) / (job.id + '.mp4')
        output.write_bytes(b'video')
        store.mark_completed(job.id, {'video_path': str(output)})

        public = 'https://video.example.org/video-demo'
        with mock.patch.dict(os.environ, {'PHANMOVIE_PUBLIC_BASE_URL': public + '/'}):
            reset_settings_cache()
            client = create_app(start_workers=False).test_client()

        headers = {'X-Forwarded-Host': 'video.example.org:31818', 'X-Forwarded-Proto': 'http'}
        path = BASE + '/' + job.id
        expected = public + '/download/output/' + job.id + '.mp4'
        for prefix in ('', '/video-demo', '/other-route'):
            with self.subTest(prefix=prefix):
                response = client.get(prefix + path, headers={**headers, 'X-Forwarded-Prefix': prefix})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json['model'], 'phan-m1')
                self.assertEqual(response.json['url'], expected)
                self.assertEqual(response.json['content']['video_url'], expected)

    def test_msr_base64_staging_reference_binding_and_style_selection(self):
        image = BytesIO()
        Image.new('RGB', (8, 8)).save(image, format='PNG')
        png = 'data:image/png;base64,' + base64.b64encode(image.getvalue()).decode()
        response = self.post(self.body(content=[
            {'type': 'text', 'text': '@图片1 speaks with @音频1'},
            {'type': 'image_url', 'role': 'reference_image', 'image_url': png},
            {'type': 'audio_url', 'role': 'reference_audio', 'audio_url': {'url': 'data:audio/wav;base64,dm9pY2U='}},
        ], use_lora='custom'))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json['workflow_type'], 'MSR_V1')
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[0]
        self.assertEqual(job.workflow_name, 'msr_two_stages')
        self.assertEqual(job.parameters['prompt'], 'Image1 speaks with Audio1')
        self.assertTrue(Path(job.parameters['reference_images'][0]).is_file())
        self.assertEqual(Path(job.parameters['audio_ref1']).read_bytes(), b'voice')
        self.assertEqual(job.parameters['style_lora_key'], 'custom')
        self.assertEqual(job.request_metadata['v3']['workflow_type'], 'MSR_V1')

    def test_auto_background_updates_job_layout_and_prompt_together_even_with_rewrite_toggle_off(self):
        from phanmovie_service.preprocess_msr import _parse_auto_background
        import json
        def rewrite(workflow, prompt, settings, **kwargs):
            refs = kwargs['msr_refs']
            self.assertTrue(refs.auto_background)
            text, _, _, layout = _parse_auto_background(json.dumps({
                'background_image_index': 1, 'Image1': 'a garden', 'Image2': 'a woman',
                'enhanced_prompt': 'Image2 walks through Image1.',
            }), refs, workflow)
            return text, {'reference_layout': layout}
        self.enhance_mock.side_effect = rewrite
        response = self.post(self.body(content=[{'type': 'text', 'text': 'Image2 walks in Image1'},
            {'type': 'image_url', 'image_url': reference_png(1)},
            {'type': 'image_url', 'image_url': reference_png(2)}],
            parameters={'preprocess_prompt': False}))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        self.assertEqual([Path(p).read_bytes() for p in job.parameters['reference_images']], [png_bytes(2)])
        self.assertEqual(Path(job.parameters['background_image']).read_bytes(), png_bytes(1))
        self.assertFalse(job.parameters['auto_classify_background'])
        self.assertIn('Image1 walks through Image2.', job.parameters['prompt'])
        self.assertEqual(job.request_metadata['prompt_preprocess']['reference_layout']['input_to_slot'], {'2': 1, '1': 2})
        self.assertEqual(self.enhance_mock.call_count, 1)

    def test_background_skipped_still_requires_enhancement(self):
        response = self.post(self.body(background_image='skipped', content=[
            {'type': 'text', 'text': 'a cat'},
            {'type': 'image_url', 'image_url': reference_png()},
        ], parameters={'preprocess_prompt': False}))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        self.enhance_mock.assert_called_once()
        self.assertIsNone(self.captured[-1].parameters['background_image'])

    def test_service_override_skips_rewrite_without_reporting_a_rewrite_or_fallback(self):
        os.environ['PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT'] = ' ON '
        self.app.extensions['settings'] = get_settings(reload=True)
        self.headers = {'X-Phanmovie-Prompt-Trace': 'test-trace'}
        response = self.post(self.body(parameters={'preprocess_prompt': True, 'enhance_prompt': True}))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        self.enhance_mock.assert_not_called()
        job = self.captured[-1]
        self.assertEqual(job.parameters['prompt'], 'a cat')
        self.assertFalse(job.parameters['preprocess_prompt'])
        self.assertNotIn('enhance_prompt', job.parameters)
        metadata = self.client.get(BASE + '/' + job.id, headers=self.headers).json['metadata']
        self.assertEqual(metadata['stage'], 'queued')
        self.assertNotIn('prompt_preprocess', metadata)
        self.assertEqual(json.loads((archive_dir(job) / 'rewrite.json').read_text()), {
            'original_prompt': 'a cat', 'effective_prompt': 'a cat',
            'enhanced_prompt': None, 'enhancement_fallback': False,
        })

    def test_service_override_preserves_msr_slots_without_background_detection(self):
        os.environ['PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT'] = 'true'
        self.app.extensions['settings'] = get_settings(reload=True)
        for workflow, background in [('msr_two_stages', None), ('dfr_msr', reference_png(5))]:
            with self.subTest(workflow=workflow):
                self.submitted.clear()
                content = [{'type': 'text', 'text': '@图片1 speaks with @音频1'}] + [
                    {'type': 'image_url', 'image_url': reference_png(i)}
                    for i in range(1, 5 if background else 6)
                ] + [{'type': 'audio_url', 'audio_url': 'dm9pY2U='}]
                response = self.post(self.body(workflow=workflow, content=content, background_image=background))
                self.assertEqual(response.status_code, 200, response.json)
                self.assertTrue(self.submitted.wait(2))
                self.enhance_mock.assert_not_called()
                job = self.captured[-1]
                params = job.parameters
                self.assertEqual(params['prompt'], 'Image1 speaks with Audio1')
                self.assertFalse(params['auto_classify_background'])
                self.assertEqual([Path(p).read_bytes() for p in params['reference_images']],
                                 [png_bytes(i) for i in range(1, 5)])
                self.assertEqual(Path(params['audio_ref1']).read_bytes(), b'voice')
                if background:
                    self.assertEqual(Path(params['background_image']).read_bytes(), png_bytes(5))
                else:
                    self.assertIsNone(params['background_image'])
                    self.assertEqual(job.request_metadata['prompt_preprocess']['discarded_input_indices'], [5])

    def test_service_override_requires_a_valid_boolean(self):
        key = 'PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT'
        self.assertFalse(get_settings(reload=True).service_disable_prompt_enhancement)
        os.environ[key] = 'false'
        self.assertFalse(get_settings(reload=True).service_disable_prompt_enhancement)
        os.environ[key] = 'maybe'
        with self.assertRaisesRegex(ValueError, key):
            get_settings(reload=True)

    def test_joint_classification_failure_blocks_submission(self):
        from phanmovie_service.preprocess import PreprocessError
        self.enhance_mock.side_effect = PreprocessError('all models failed')
        images = [reference_png(i) for i in range(1, 6)]
        response = self.post(self.body(content=[{'type': 'text', 'text': 'Image1 speaks with Audio1'}] + [
            {'type': 'image_url', 'image_url': image} for image in images
        ] + [{'type': 'audio_url', 'audio_url': 'dm9pY2U='}]))
        self.assertEqual(response.status_code, 200, response.json)
        result = self.wait_for_failure(response.json['id'])
        self.assertFalse(self.submitted.is_set())
        self.assertEqual(result['error'], {'code': 'server_error', 'message': '输入内容不合法，请修改提示词后重试'})
        self.assertNotIn('errormsg', result)
        job = self.app.extensions['job_store'].get(response.json['id'])
        self.assertFalse(job.request_metadata['prompt_preprocess']['enhancement_fallback'])
        archive = archive_dir(job)
        rewrite = json.loads((archive / 'rewrite.json').read_text())
        self.assertFalse(rewrite['enhancement_fallback'])
        self.assertIsNone(rewrite['enhanced_prompt'])
        record = json.loads((archive / 'request.json').read_text())
        self.assertTrue(all(set(image) == {'role', 'file'} for image in record['images']))
        self.assertEqual([(archive / image['file']).read_bytes() for image in record['images']],
                         [base64.b64decode(image) for image in images])
        self.assertEqual(Path(job.parameters['audio_ref1']).read_bytes(), b'voice')

    def test_automatic_background_preserves_audio_on_two_subjects(self):
        from phanmovie_service.preprocess_msr import _parse_auto_background
        import json
        def rewrite(workflow, prompt, settings, **kwargs):
            text, _, _, layout = _parse_auto_background(json.dumps({
                'background_image_index': 3, 'Image1': 'a woman', 'Image2': 'a man', 'Image3': 'a garden',
                'enhanced_prompt': 'Image1 and Image2 talk in Image3 using Audio1 and Audio2.',
            }), kwargs['msr_refs'], workflow)
            return text, {'reference_layout': layout}
        self.enhance_mock.side_effect = rewrite
        response = self.post(self.body(content=[{'type': 'text', 'text': 'talk'}] + [
            {'type': 'image_url', 'image_url': reference_png(i)} for i in range(1, 4)
        ] + [{'type': 'audio_url', 'audio_url': base64.b64encode(str(i).encode()).decode()} for i in range(1, 3)]))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        self.assertEqual([Path(p).read_bytes() for p in job.parameters['reference_images']],
                         [png_bytes(1), png_bytes(2)])
        self.assertEqual(Path(job.parameters['background_image']).read_bytes(), png_bytes(3))
        self.assertEqual(Path(job.parameters['audio_ref1']).read_bytes(), b'1')
        self.assertEqual(Path(job.parameters['audio_ref2']).read_bytes(), b'2')

    def test_explicit_console_text_workflows(self):
        for workflow in ('ti2vid_two_stages', 'dfr_high_quality'):
            with self.subTest(workflow=workflow):
                self.submitted.clear()
                response = self.post(self.body(workflow=workflow, parameters={'preprocess_prompt': False}))
                self.assertEqual(response.status_code, 200, response.json)
                self.assertEqual(response.json['workflow'], workflow)
                self.assertTrue(self.submitted.wait(2))
                job = self.captured[-1]
                self.assertEqual(job.workflow_name, workflow)
                if workflow == 'ti2vid_two_stages':
                    self.assertNotIn('spatial_upscalings', job.parameters)
                    self.assertNotIn('temporal_upscalings', job.parameters)

    def test_first_frame_stages_into_both_workflows_and_reports_actual_dimensions(self):
        from phanmovie_service.api.v3 import adaptive_dimensions
        from phanmovie_executor.worker.cli_runner import build_cli_argv
        from phanmovie_executor.worker.messages import JobMessage
        from phanmovie_executor.supervisor import _settings_snapshot

        for workflow, rounds in [('ti2vid_two_stages', None), ('dfr_high_quality', 1), ('dfr_high_quality', 2)]:
            with self.subTest(workflow=workflow, rounds=rounds):
                self.submitted.clear()
                controls = {'preprocess_prompt': False}
                if rounds is not None:
                    controls['spatial_upscalings'] = rounds
                response = self.post(self.body(workflow=workflow, resolution='720p', content=[
                    {'type': 'text', 'text': 'a cat turns'}, first_frame(raw=rounds == 2),
                ], parameters=controls))
                self.assertEqual(response.status_code, 200, response.json)
                self.assertEqual(response.json['workflow_type'], 'I2V')
                self.assertEqual(response.json['ratio'], 'adaptive')
                self.assertIsNone(response.json['dimensions'])
                self.assertNotIn('msr_version', response.json)
                self.assertTrue(self.submitted.wait(2))
                job = self.captured[-1]
                self.assertEqual(job.workflow_name, workflow)
                source = Path(job.parameters['image'])
                self.assertEqual(source.parent, Path(job.work_dir))
                with Image.open(source) as image:
                    self.assertEqual(image.size, (320, 640))
                expected = adaptive_dimensions('720p', (320, 640), 128 if rounds == 2 else 64)
                self.assertEqual((job.parameters['width'], job.parameters['height']), expected)
                result = self.client.get(BASE + '/' + job.id, headers=self.headers).json
                self.assertEqual(result['metadata']['dimensions'], f'{expected[0]}x{expected[1]}')
                msg = JobMessage(job.id, job.workflow_name, job.parameters, job.output_dir, job.work_dir)
                argv = build_cli_argv(msg, settings_snapshot=_settings_snapshot(get_settings()))
                self.assertEqual(argv[argv.index('--image')+1:argv.index('--image')+4],
                                 [str(source), '0', '1.0'])

    def test_first_frame_invalid_combinations_rejected_before_task_creation(self):
        frame = first_frame()
        text = {'type': 'text', 'text': 'a cat'}
        invalid = [
            self.body(content=[text, frame, frame]),
            self.body(content=[text, frame], ratio='16:9'),
            self.body(content=[text, frame], workflow='msr_two_stages'),
            self.body(content=[text, frame], workflow='dfr_msr'),
            self.body(content=[text], ratio='adaptive'),
        ]
        for extra in [
            {'type': 'image_url', 'role': 'reference_image', 'image_url': reference_png()},
            {'type': 'image_url', 'role': 'background_image', 'image_url': reference_png()},
            {'type': 'audio_url', 'role': 'reference_audio', 'audio_url': 'dm9pY2U='},
        ]:
            invalid.append(self.body(content=[text, frame, extra]))
        invalid += [
            self.body(content=[text, last_frame()]),                     # last without first
            self.body(content=[text, frame, last_frame(), last_frame()]),  # two last frames
            self.body(content=[text, frame, last_frame()], workflow='dfr_high_quality'),
            self.body(content=[text, frame, last_frame()], ratio='16:9'),
            self.body(content=[text, frame, last_frame(), {
                'type': 'audio_url', 'role': 'reference_audio', 'audio_url': 'dm9pY2U='}]),
        ]
        for body in invalid:
            with self.subTest(body=body):
                self.assertEqual(self.post(body).status_code, 400)
        self.assertEqual(self.app.extensions['job_store'].all_jobs_snapshot(), [])

    def test_first_last_frame_stages_both_images_and_binds_terminal_latent(self):
        from phanmovie_executor.worker.cli_runner import build_cli_argv
        from phanmovie_executor.worker.messages import JobMessage
        from phanmovie_executor.supervisor import _settings_snapshot
        # Prompt is optional: omitting it falls back to the interpolation prompt.
        response = self.post(self.body(content=[first_frame(), last_frame((640, 320))],
                                       duration=5, parameters={'preprocess_prompt': False}))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json['workflow_type'], 'FLI')
        self.assertNotIn('msr_version', response.json)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        self.assertEqual(job.workflow_name, 'ti2vid_two_stages')
        self.assertIn('starting image to the ending image', job.parameters['prompt'])
        first, last = Path(job.parameters['image']), Path(job.parameters['last_image'])
        self.assertNotEqual(first, last)
        for path in (first, last):
            self.assertEqual(path.parent, Path(job.work_dir))
            self.assertTrue(path.is_file())
        # Output size follows the first frame, not the last.
        with Image.open(first) as image:
            self.assertEqual(image.size, (320, 640))
        self.assertEqual(job.parameters['width'] < job.parameters['height'], True)
        msg = JobMessage(job.id, job.workflow_name, job.parameters, job.output_dir, job.work_dir)
        argv = build_cli_argv(msg, settings_snapshot=_settings_snapshot(get_settings()))
        images = [argv[i + 1:i + 5] for i, a in enumerate(argv) if a == '--image']
        from app.workflows.base import resolve_frame_budget
        num_frames = resolve_frame_budget(None, job.parameters['seconds'], job.parameters['fps'])
        self.assertEqual(images[0][:3], [str(first), '0', '1.0'])
        self.assertEqual(images[1], [str(last), str(num_frames - 8), '0.7', 'replace'])

    def test_first_last_frame_rejects_removed_binding_parameter(self):
        for binding in ('guide', 'replace'):
            response = self.post(self.body(content=[first_frame(), last_frame()], parameters={
                'last_image_binding': binding,
            }))
            self.assertEqual(response.status_code, 400, response.json)

    def test_first_last_frame_enhancer_receives_both_local_images(self):
        response = self.post(self.body(content=[{'type': 'text', 'text': 'a cat'}, first_frame(), last_frame()]))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        kwargs = self.enhance_mock.call_args.kwargs
        self.assertEqual(kwargs['image'], job.parameters['image'])
        self.assertEqual(kwargs['last_image'], job.parameters['last_image'])

    def test_first_frame_default_routing_and_enhancer_use_local_image(self):
        response = self.post(self.body(content=[{'type': 'text', 'text': 'a cat'}, first_frame()]))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[-1]
        self.assertEqual(job.workflow_name, 'ti2vid_two_stages')
        self.assertEqual(self.enhance_mock.call_args.kwargs['image'], job.parameters['image'])
        self.assertTrue(Path(job.parameters['image']).is_file())

    def test_media_urls_rejected_before_creation_and_archiving(self):
        text = {'type': 'text', 'text': 'hello'}
        url = '  HtTpS://example.invalid/input?signature=private-value  '
        ref = {'type': 'image_url', 'image_url': reference_png()}
        cases = [
            self.body(content=[text, {'type': 'image_url', 'image_url': url}]),
            self.body(content=[text, ref], background_image=url),
            self.body(content=[text, ref, {'type': 'audio_url', 'audio_url': url}]),
            self.body(content=[text, ref, {'type': 'audio_url', 'audio_url': {'url': url}}]),
            # Even references beyond the backend limit must pass validation.
            self.body(content=[text] + [ref] * 5 + [{'type': 'image_url', 'image_url': url}]),
        ]
        for role in ('first_frame', 'last_frame', 'reference_image', 'background_image'):
            prefix = [text, first_frame()] if role == 'last_frame' else [text]
            cases.append(self.body(content=prefix + [
                {'type': 'image_url', 'role': role, 'image_url': {'url': url}}]))
        for value in ('http://example.invalid/frame.jpg', 'file:///tmp/frame.png',
                      'data:image/png;base64,https://example.invalid/a', 'invalid-base64', 'data:image/png;base64,'):
            cases.append(self.body(content=[text, {'type': 'image_url', 'image_url': value}]))
        with mock.patch.object(self.app.extensions['job_store'], 'create') as create:
            for i, body in enumerate(cases):
                with self.subTest(case=i):
                    response = self.post(body)
                    self.assertEqual(response.status_code, 400, response.json)
                    self.assertIn('Base64', response.json['error'])
                    self.assertNotIn('private-value', response.get_data(as_text=True))
            create.assert_not_called()
        self.assertFalse((Path(self.tmp.name) / '_request_archive').exists())
        self.assertFalse(self.submitted.is_set())

    def test_first_frame_exif_orientation_and_adaptive_grid(self):
        from phanmovie_service.api.v3 import adaptive_dimensions
        image = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new('RGB', (320, 640)).save(image, format='JPEG', exif=exif)
        value = 'data:image/jpeg;base64,' + base64.b64encode(image.getvalue()).decode()
        response = self.post(self.body(content=[{'type': 'text', 'text': 'a cat'},
            {'type': 'image_url', 'role': 'first_frame', 'image_url': {'url': value}}],
            parameters={'preprocess_prompt': False}))
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.submitted.wait(2))
        with Image.open(self.captured[-1].parameters['image']) as normalized:
            self.assertEqual(normalized.size, (640, 320))
        for size in ((16, 9), (9, 16), (1, 1), (7, 1)):
            for resolution in ('480p', '720p', '1080p'):
                for divisor in (64, 128):
                    dims = adaptive_dimensions(resolution, size, divisor)
                    self.assertTrue(all(256 <= n <= 1920 and n % divisor == 0 for n in dims))
        with self.assertRaises(ValueError):
            adaptive_dimensions('720p', (10, 1))

    def test_explicit_msr_overrides_reference_default(self):
        from dataclasses import replace
        self.app.extensions['settings'] = replace(get_settings(), reference_workflow='dfr_msr')
        response = self.post(self.body(workflow='msr_two_stages', content=[
            {'type': 'text', 'text': 'a cat'},
            {'type': 'image_url', 'image_url': reference_png()},
        ], parameters={'preprocess_prompt': False}))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        self.assertEqual(self.captured[-1].workflow_name, 'msr_two_stages')

    def test_explicit_workflow_validation(self):
        invalid = [self.body(workflow=value) for value in (None, '', [], 'unknown', 'msr_two_stages', 'dfr_msr')]
        for workflow in ('ti2vid_two_stages', 'dfr_high_quality'):
            invalid.append(self.body(workflow=workflow, content=[
                {'type': 'text', 'text': 'a cat'},
                {'type': 'image_url', 'image_url': reference_png()},
            ]))
        for body in invalid:
            with self.subTest(body=body):
                self.assertEqual(self.post(body).status_code, 400)
        self.assertEqual(self.app.extensions['job_store'].all_jobs_snapshot(), [])

    def test_console_defaults_are_used_by_jobs_and_explicit_zero_wins(self):
        from dataclasses import replace
        self.app.extensions['settings'] = replace(get_settings(), msr_num_inference_steps=42)
        config = self.client.get('/api/v3/contents/generations/config', headers=self.headers).json
        defaults = config['console_advanced_defaults']
        self.assertEqual(defaults['msr_two_stages']['num_inference_steps'], 42)
        self.assertEqual(defaults['ti2vid_two_stages']['video_stg'], 1.0)
        for workflow in ('ti2vid_two_stages', 'msr_two_stages'):
            with self.subTest(workflow=workflow):
                self.submitted.clear()
                content = [{'type': 'text', 'text': 'a cat'}]
                if workflow == 'msr_two_stages':
                    content.append({'type': 'image_url', 'image_url': reference_png()})
                response = self.post(self.body(workflow=workflow, content=content,
                                               parameters={'preprocess_prompt': False}))
                self.assertEqual(response.status_code, 200, response.json)
                self.assertTrue(self.submitted.wait(2))
                params = self.captured[-1].parameters
                for key, value in defaults[workflow].items():
                    self.assertEqual(params[key], value)
        self.submitted.clear()
        response = self.post(self.body(workflow='ti2vid_two_stages', parameters={
            'preprocess_prompt': False, 'video_stg': 0, 'video_cfg': 4.5,
        }))
        self.assertEqual(response.status_code, 200, response.json)
        self.assertTrue(self.submitted.wait(2))
        self.assertEqual(self.captured[-1].parameters['video_stg'], 0)
        self.assertEqual(self.captured[-1].parameters['video_cfg'], 4.5)

    def test_post_returns_before_assets_are_staged_and_failures_poll(self):
        entered, release, done = threading.Event(), threading.Event(), threading.Event()

        def staging(*args):
            entered.set()
            release.wait(2)
            done.set()
            raise ValueError('invalid image data')

        with mock.patch('phanmovie_service.api.v3._stage_asset', side_effect=staging):
            response = self.post(self.body(content=[
                {'type': 'text', 'text': 'hello'},
                {'type': 'image_url', 'image_url': reference_png()},
            ]))
            self.assertEqual(response.status_code, 200)
            self.assertTrue(entered.wait(2))
            self.assertFalse(release.is_set())
            self.assertEqual(self.client.get(BASE + '/' + response.json['id'], headers=self.headers).json['status'], 'queued')
            release.set()
            self.assertTrue(done.wait(2))
        result = self.wait_for_failure(response.json['id'])
        self.assertEqual(result['error'], {
            'code': 'server_error', 'message': 'invalid image data',
        })
        job = self.app.extensions['job_store'].get(response.json['id'])
        self.assertEqual(job.request_metadata['monitoring']['code'], 'E1099')

    def test_inline_decode_error_is_distinct_from_image_validation(self):
        from phanmovie_service.api.v3 import _stage_asset

        with self.assertRaisesRegex(ValueError, 'invalid audio base64 payload') as error:
            _stage_asset('bad-base64', 'audio', self.tmp.name)
        self.assertEqual(error.exception.code, 'E1006')

    def test_truncated_png_gets_input_code_before_any_model_attempt(self):
        png = png_bytes(1)
        truncated = base64.b64encode(png[:png.index(b'IDAT') + 6]).decode()
        response = self.post(self.body(content=[
            {'type': 'text', 'text': 'hello'},
            {'type': 'image_url', 'role': 'reference_image', 'image_url': truncated},
        ]))
        task = response.json['id']
        result = self.wait_for_failure(task)
        self.assertEqual(result['error'], {'code': 'server_error', 'message': 'Truncated File Read'})
        job = self.app.extensions['job_store'].get(task)
        self.assertEqual(job.request_metadata['monitoring'], {'code': 'E1001', 'model': 'none'})
        self.enhance_mock.assert_not_called()
        self.assertFalse(self.submitted.is_set())

    def test_gpu_oom_is_redacted_only_in_task_response(self):
        store = self.app.extensions['job_store']
        for code, message in (
            ('server_error', 'cli_runner exited rc=1\n  File "/srv/worker.py", line 42\n'
                             'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 13.03 GiB.\n'
                             'GPU 0 has a total capacity of 79.25 GiB.\nJOB_DONE rc=1'),
            ('server_error', 'RuntimeError: CUDA error: out of memory'),
            ('server_error', 'CUDA OOM during inference'),
            ('server_error', 'GPU out of memory'),
            ('server_error', 'CUDA_ERROR_OUT_OF_MEMORY'),
            ('server_error', 'torch.cuda.OutOfMemoryError: allocation failed'),
            ('gpu_out_of_memory', 'internal allocation details'),
        ):
            with self.subTest(message=message):
                job = store.create(workflow_name='msr_two_stages',
                                   parameters={'prompt': 'cat'}, output_root=self.tmp.name)
                store.mark_failed(job.id, message, code=code)
                response = self.client.get(BASE + '/' + job.id)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json['status'], 'failed')
                self.assertEqual(response.json['metadata']['stage'], 'failed')
                self.assertEqual(response.json['progress'], 100)
                self.assertEqual(response.json['error'], {
                    'code': 'gpu_out_of_memory',
                    'message': 'Insufficient GPU memory. Please reduce the video resolution, '
                               'duration, or number of reference images and retry.',
                })
                self.assertEqual(store.get(job.id).error, {'code': code, 'message': message})

    def test_failed_task_error_is_object_with_string_code_and_message(self):
        store = self.app.extensions['job_store']
        for error, expected in (
            ({'code': 'server_error', 'message': 'inference exceeded LTX_TIMEOUT=3600s'},
             {'code': 'server_error', 'message': 'inference exceeded LTX_TIMEOUT=3600s'}),
            ({'code': 'server_restarted', 'message': 'task interrupted by server restart'},
             {'code': 'server_restarted', 'message': 'task interrupted by server restart'}),
            ({'message': 'CPU allocator: out of memory'},
             {'code': 'server_error', 'message': 'CPU allocator: out of memory'}),
            ({'message': 'CUDA error: invalid device ordinal'},
             {'code': 'server_error', 'message': 'CUDA error: invalid device ordinal'}),
            (None, {'code': 'server_error', 'message': 'generation failed'}),
            ({'message': 'older failure'}, {'code': 'server_error', 'message': 'older failure'}),
            ({'code': 'server_error'}, {'code': 'server_error', 'message': 'generation failed'}),
        ):
            with self.subTest(error=error):
                job = store.create(workflow_name='ti2vid_two_stages',
                                   parameters={'prompt': 'cat'}, output_root=self.tmp.name)
                store.mark_failed(job.id, 'failure')
                job.error = error
                response = self.client.get(BASE + '/' + job.id)
                self.assertEqual(response.status_code, 200)
                body = response.json
                self.assertEqual(body['status'], 'failed')
                self.assertEqual(body['error'], expected)
                self.assertEqual(body['progress'], 100)
                self.assertEqual(body['metadata']['stage'], 'failed')
                self.assertEqual(body['framespersecond'], 24)
                for key in ('url', 'content', 'usage'):
                    self.assertNotIn(key, body)

    def test_validation_and_unsupported_routes(self):
        old_model = self.post(self.body(model='phanmovie-0.1'))
        self.assertEqual(old_model.status_code, 400)
        self.assertEqual(old_model.json['error'], "model must be 'phan-m1'")
        for body in ([], None, self.body(model='wrong'), self.body(duration=0.5),
                     self.body(duration=True), self.body(fps=0), self.body(seed=-1),
                     self.body(use_lora='unknown'), self.body(content=[{'type': 'video_url', 'video_url': 'x'}]),
                     self.body(content=[{'type': 'image_url', 'role': 'last_frame', 'image_url': 'x'}])):
            with self.subTest(body=body):
                self.assertEqual(self.post(body).status_code, 400)
        self.assertEqual(self.client.get(BASE + '/unknown', headers=self.headers).status_code, 404)
        self.assertEqual(self.client.get('/health').status_code, 200)
        self.assertEqual(self.client.get('/queue').status_code, 200)
        self.assertEqual(self.client.post('/interrupt', headers=self.headers).status_code, 501)

    def test_console_config_controls_and_preprocess_switch(self):
        self.assertEqual(self.client.get('/api/v3/contents/generations/config').status_code, 200)
        config = self.client.get('/api/v3/contents/generations/config', headers=self.headers).json
        self.assertEqual(config['model'], 'phan-m1')
        self.assertEqual(config['console_reference_workflow'], 'msr_two_stages')
        self.assertEqual(config['console_workflows'], ['ti2vid_two_stages', 'msr_two_stages', 'dfr_high_quality'])
        self.assertEqual(config['last_frame_workflows'], ['ti2vid_two_stages'])
        self.assertEqual(config['dimensions']['720p']['16:9'], [1280, 704])
        response = self.post(self.body(workflow='dfr_high_quality', parameters={
            'preprocess_prompt': False, 'enhance_prompt': True, 'spatial_upscalings': 2,
        }))
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.submitted.wait(2))
        job = self.captured[0]
        self.assertTrue(job.parameters['preprocess_prompt'])
        self.assertNotIn('enhance_prompt', job.parameters)
        self.enhance_mock.assert_called_once()
        self.assertEqual(job.parameters['height'] % 128, 0)
        stage = self.client.get(BASE + '/' + job.id, headers=self.headers).json
        self.assertIn('progress', stage)
        self.assertIn('metadata', stage)
        self.assertEqual(self.post(self.body(parameters={'transformer_path': '/bad'})).status_code, 400)

    def test_caps_and_v2_report_actual_capability(self):
        from phanmovie_service.api.v3 import parse_request
        content = [{'type': 'text', 'text': 'hello'}] + [
            {'type': 'image_url', 'image_url': reference_png()} for _ in range(9)
        ] + [{'type': 'audio_url', 'audio_url': 'dm9pY2U='} for _ in range(3)]
        name, params, meta, warnings = parse_request(self.body(content=content, msr_version='v2'), get_settings())
        self.assertEqual(name, 'msr_two_stages')
        self.assertEqual(len(params['reference_images']), 5)
        self.assertNotIn('audio_ref3', params)
        self.assertEqual(meta['workflow_type'], 'MSR')
        self.assertEqual(len(warnings), 3)

    def test_lora_spec_parsing_and_settings_normalisation(self):
        from app.config import Settings, parse_lora_spec
        self.assertEqual(parse_lora_spec('/path/to/loraA.safetensors:0.5,/path/to/loraB.safetensors:0.7'),
                         [('/path/to/loraA.safetensors', 0.5), ('/path/to/loraB.safetensors', 0.7)])
        self.assertEqual(parse_lora_spec(' /a , ,/b:-0.25', 0.9), [('/a', 0.9), ('/b', -0.25)])
        self.assertEqual(parse_lora_spec(''), [])
        with self.assertRaises(ValueError):
            parse_lora_spec('/a:nan')
        s = Settings(model_root='/root', style_lora_path='/a.safetensors:0.5,b.safetensors', style_lora_strength=0.8,
                     style_lora_map='{"duo":"x.safetensors:0.3,/y.safetensors:0.6"}')
        self.assertEqual(s.style_loras(), {
            'phanmovie': '/a.safetensors:0.5,/root/b.safetensors:0.8',
            'duo': '/root/x.safetensors:0.3,/y.safetensors:0.6',
        })

    def test_style_override_is_private_to_each_job(self):
        snapshot = {'style_lora_path': '/global', 'style_lora_map': {'custom': '/custom'}}
        for key, expected in [(None, '/global'), ('', ''), ('custom', '/custom')]:
            job = SimpleNamespace(parameters={'style_lora_key': key})
            self.assertEqual(settings_for_job(job, snapshot)['style_lora_path'], expected)
            self.assertEqual(snapshot['style_lora_path'], '/global')
