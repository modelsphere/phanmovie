"""Exercise the local client against a fake HTTP API, without GPU generation."""
import base64
from contextlib import redirect_stdout, redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import tempfile
import threading
from unittest import TestCase

from scripts import smoke_v3


class SmokeClientTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.refs = Path(self.tmp.name) / 'references'
        self.refs.mkdir()
        for name in ('image1.png', 'image2.png', 'image3.png', 'audio1.mp3', 'audio2.mp3'):
            (self.refs / name).write_bytes(name.encode())
        self.payloads, self.auth, self.polls = [], [], {}
        self.fail = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, value, status=200):
                blob = json.dumps(value).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

            def do_POST(self):
                outer.auth.append(self.headers.get('Authorization'))
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                outer.payloads.append(body)
                if self.path != '/prefix' + smoke_v3.TASKS:
                    return self.reply({'error': 'wrong URL'}, 404)
                task_id = 'job' + str(len(outer.payloads))
                outer.polls[task_id] = 0
                self.reply({'success': True, 'task_id': task_id, 'id': task_id,
                            'workflow_type': 'MSR_V1' if len(body['content']) > 1 else 'T2V'})

            def do_GET(self):
                outer.auth.append(self.headers.get('Authorization'))
                if self.path.startswith('/prefix/download/'):
                    blob = b'fake-mp4-output'
                    self.send_response(200)
                    self.send_header('Content-Type', 'video/mp4')
                    self.send_header('Content-Length', str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                    return
                task_id = self.path.rsplit('/', 1)[-1]
                if task_id not in outer.polls:
                    return self.reply({'error': 'not found'}, 404)
                outer.polls[task_id] += 1
                n = outer.polls[task_id]
                if outer.fail:
                    return self.reply({'status': 'failed', 'error': 'fake model failure'})
                if n == 1:
                    return self.reply({'error': 'gateway'}, 503)
                if n <= 3:
                    return self.reply({'status': 'queued' if n == 2 else 'running'})
                # Test the content.video_url fallback and absolute prefixed URL.
                self.reply({'status': 'succeeded', 'content': {'video_url':
                            outer.url + '/download/' + task_id + '.mp4'}})

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}/prefix'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def args(self, case='all'):
        return ['--url', self.url, '--case', case,
                '--references-dir', str(self.refs), '--output-dir', str(Path(self.tmp.name)/'outputs'),
                '--poll-interval', '0.001', '--timeout', '3', '--request-timeout', '1']

    def test_both_submit_poll_download_and_reference_pair_order(self):
        with redirect_stdout(StringIO()) as responses, redirect_stderr(StringIO()):
            result = smoke_v3.main(self.args())
        self.assertEqual(result, 0)
        logged = responses.getvalue()
        self.assertEqual(logged.count('[response] POST '), 2)
        self.assertEqual(logged.count('[response] GET '), 8)
        self.assertIn('(HTTP 503)', logged)
        self.assertIn('"error": "gateway"', logged)
        self.assertIn('"task_id": "job1"', logged)
        self.assertIn('"status": "succeeded"', logged)
        self.assertIn('"video_url":', logged)
        self.assertNotIn('test-token', logged)
        self.assertEqual(len(self.payloads), 2)
        self.assertEqual([p['model'] for p in self.payloads], ['phan-m1', 'phan-m1'])
        self.assertEqual(len(self.payloads[0]['content']), 1)
        refs = self.payloads[1]['content'][1:]
        self.assertEqual([b['type'] for b in refs], ['image_url']*3 + ['audio_url']*2)
        for block, name in zip(refs, ['image1.png','image2.png','image3.png','audio1.mp3','audio2.mp3']):
            data = block[block['type']].split(',', 1)[1]
            self.assertEqual(base64.b64decode(data), name.encode())
        outputs = list((Path(self.tmp.name)/'outputs').glob('*.mp4'))
        self.assertEqual(len(outputs), 2)
        self.assertTrue(all(p.read_bytes() == b'fake-mp4-output' for p in outputs))
        self.assertFalse(list((Path(self.tmp.name)/'outputs').glob('*.part')))
        self.assertTrue(self.auth)
        self.assertTrue(all(v is None for v in self.auth))

    def test_failed_task_returns_nonzero_without_video(self):
        self.fail = True
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors:
            result = smoke_v3.main(self.args('t2v'))
        self.assertEqual(result, 1)
        self.assertIn('fake model failure', errors.getvalue())
        self.assertFalse((Path(self.tmp.name)/'outputs').exists())

    def test_missing_references_fail_before_any_request(self):
        (self.refs/'image3.png').unlink()
        with redirect_stderr(StringIO()) as errors:
            result = smoke_v3.main(self.args())
        self.assertEqual(result, 2)
        self.assertIn('image3.png', errors.getvalue())
        self.assertEqual(self.payloads, [])

    def test_poll_deadline_and_invalid_timeout(self):
        from unittest.mock import patch
        with patch.object(smoke_v3, 'request_json', return_value={'status':'running'}):
            with self.assertRaises(TimeoutError):
                smoke_v3.poll_task(self.url, 'job', timeout=0.01, interval=0.001, request_timeout=1)
        with redirect_stderr(StringIO()):
            self.assertEqual(smoke_v3.main(self.args('t2v') + ['--timeout', 'nan']), 2)
