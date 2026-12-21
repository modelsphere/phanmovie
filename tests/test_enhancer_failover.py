"""CPU-only failover tests using local chat-completions servers."""
import json
import os
import socket
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from unittest import TestCase, mock

from phanmovie_service import preprocess, preprocess_msr
from app.jobs import JobStore


class ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.calls.append(payload)
        self.server.request_log.append((self.server.server_port, self.path,
                                        self.headers.get('Authorization'), payload['model']))
        outcome = self.server.outcomes[payload['model']]
        if callable(outcome):
            outcome(self)
            return
        if isinstance(outcome, int):
            status, body, mime = outcome, b'{"error":{"message":"unavailable"}}', 'application/json'
        elif isinstance(outcome, bytes):
            status, body, mime = 200, outcome, 'text/event-stream'
        elif isinstance(outcome, dict):
            status, body, mime = 200, json.dumps(outcome).encode(), 'application/json'
        else:
            status, mime = 200, 'application/json'
            body = json.dumps({'choices': [{'message': {'content': outcome}}]}).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class EnhancerFailoverTests(TestCase):
    @classmethod
    def setUpClass(cls):
        def start_server():
            server = ThreadingHTTPServer(('127.0.0.1', 0), ChatHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cls.addClassCleanup(server.server_close)
            cls.addClassCleanup(thread.join)
            cls.addClassCleanup(server.shutdown)
            return server

        cls.server = start_server()
        cls.backup = start_server()

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server.calls = []
        self.backup.calls = []
        self.request_log = self.server.request_log = self.backup.request_log = []
        self.server.outcomes = {'first': 503, 'second': 'better prompt', 'third': 'unused'}
        self.backup.outcomes = {'first': 'backup prompt', 'second': 'unused', 'third': 'unused'}
        self.cfg = preprocess.EnhancerConfig(
            base_url=f'http://127.0.0.1:{self.server.server_port}/v1',
            model=' first, , second, third, ', timeout_s=1,
        )
        self.primary_url = self.cfg.base_url
        self.backup_url = f'http://127.0.0.1:{self.backup.server_port}/v1'
        self.multi = replace(self.cfg, base_url=f'{self.primary_url}, {self.backup_url}', api_key='test-key')

    def models_called(self):
        return [call['model'] for call in self.server.calls]

    def private_first(self, **overrides):
        from app.config import Settings
        return replace(Settings(), **{
            'enhancer_external_first': False,
            'enhancer_primary_base_url': self.primary_url,
            'enhancer_base_url': self.backup_url, 'enhancer_model': 'first,second', **overrides,
        })

    def test_external_timeouts_are_independent_of_primary(self):
        from app import config

        def timeouts(candidate):
            return candidate.connect_timeout_s, candidate.write_timeout_s, candidate.timeout_s

        env = {
            'PHANMOVIE_ENHANCER_BASE_URL': self.primary_url,
            'PHANMOVIE_ENHANCER_MODEL': 'external',
            'PHANMOVIE_ENHANCER_PRIMARY_BASE_URL': self.backup_url,
        }
        with (
            mock.patch.object(config, 'load_env', return_value=env),
            mock.patch.object(config, '_SETTINGS_SINGLETON', None),
        ):
            external, primary = preprocess.config_from_settings(config.get_settings()).candidates()
            self.assertEqual(timeouts(external), (10, 60, 60))
            self.assertEqual(timeouts(primary), (10, 10, 60))
            env.update(PHANMOVIE_ENHANCER_CONNECT_TIMEOUT_S='2.5', PHANMOVIE_ENHANCER_WRITE_TIMEOUT_S='45',
                       PHANMOVIE_ENHANCER_TIMEOUT_S='1.5', PHANMOVIE_ENHANCER_PRIMARY_TIMEOUT_S='3',
                       PHANMOVIE_ENHANCER_EXTERNAL_FIRST='false')
            primary, external = preprocess.config_from_settings(config.get_settings(reload=True)).candidates()
            self.assertEqual(timeouts(external), (2.5, 45, 1.5))
            self.assertEqual(timeouts(primary), (3, 3, 3))

    def test_invalid_external_timeouts_name_the_setting(self):
        from app import config

        for suffix in ('CONNECT_TIMEOUT_S', 'WRITE_TIMEOUT_S', 'TIMEOUT_S'):
            key = 'PHANMOVIE_ENHANCER_' + suffix
            for value in ('0', '-1', 'nan', 'inf', 'bad'):
                with (
                    self.subTest(key=key, value=value),
                    mock.patch.object(config, 'load_env', return_value={key: value}),
                ):
                    with self.assertRaisesRegex(ValueError, key):
                        config.get_settings(reload=True)

    def test_https_write_timeout_is_local_to_each_manager(self):
        from urllib3.connection import HTTPSConnection
        from urllib3.contrib.socks import SOCKSHTTPSConnection

        for proxy in ('', 'http://proxy:8080', 'https://proxy:8443', 'socks5h://proxy:1080'):
            cfg = replace(self.cfg, proxy=proxy, write_timeout_s=12.5)
            original = SOCKSHTTPSConnection if proxy.startswith('socks') else HTTPSConnection
            with (
                self.subTest(proxy=proxy),
                preprocess._new_pool(cfg) as manager,
                preprocess._new_pool(replace(cfg, write_timeout_s=cfg.connect_timeout_s)) as other,
            ):
                self.assertIs(other.pool_classes_by_scheme['https'].ConnectionCls, original)
                conn = manager.connection_from_url('https://example.invalid')._new_conn()
                self.assertIsInstance(conn, original)
                # HTTPS has already established the tunnel and verified TLS before request().
                conn.sock = mock.Mock()
                conn.request('POST', '/', body=b'payload')
                conn.sock.settimeout.assert_called_with(12.5)
                conn.sock.sendall.assert_called_with(b'payload')
                conn.close()

    def test_socket_timeouts_fall_back_to_primary(self):
        from urllib3.util import connection

        cfg = preprocess.config_from_settings(self.private_first(
            enhancer_external_first=True, enhancer_model='first', enhancer_primary_model='local',
            enhancer_connect_timeout_s=0.75, enhancer_write_timeout_s=0.1, enhancer_timeout_s=0.25,
        ))
        self.server.outcomes['local'] = 'local answer'
        connect = connection.create_connection
        for phase, expected in [('connect', 0.75), ('write', 0.1), ('read', 0.25), ('write', 0.75)]:
            # Only the external connection stalls. The local fallback uses real HTTP.
            client, peer = socket.socketpair()
            with self.subTest(phase=phase), client, peer:
                client.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
                sock = mock.Mock(wraps=client)
                events = []

                def dial(address, timeout, *args, **kwargs):
                    if address[1] != self.backup.server_port:
                        return connect(address, timeout, *args, **kwargs)
                    events.append(('connect', timeout))
                    if phase == 'connect':
                        raise socket.timeout('connect timed out')
                    client.settimeout(timeout)
                    return sock

                def send(data):
                    events.append(('write', client.gettimeout()))
                    client.sendall(data)

                def response(*args, **kwargs):
                    events.append(('read', client.gettimeout()))
                    return client.makefile(*args, **kwargs)

                sock.sendall.side_effect = send
                sock.makefile.side_effect = response
                # The peer never reads or replies. A large body fills the send buffer.
                prompt = 'x' * (512 * 1024) if phase == 'write' else 'short'
                record = mock.Mock()
                candidate = replace(cfg, on_attempt=record)
                if phase == 'write':
                    candidate = replace(candidate, write_timeout_s=expected)
                with mock.patch.object(connection, 'create_connection', side_effect=dial):
                    result = preprocess.enhance_with_model(prompt, cfg=candidate, guidance='test')
                code = {'connect': 'E2001', 'write': 'E2002', 'read': 'E2003'}[phase]
                self.assertEqual(record.call_args_list, [mock.call('first', 'failed', code=code),
                                                         mock.call('local', 'succeeded')])
                self.assertEqual(result, ('local answer', 'local'))
                self.assertEqual(events[0], ('connect', 0.75))
                self.assertEqual(events[-1], (phase, expected))

    def test_private_model_is_direct_and_uses_its_own_timeout_and_credentials(self):
        import urllib3

        with mock.patch.dict(os.environ, OPENAI_API_KEY='external-key'):
            cfg = preprocess.config_from_settings(self.private_first(
                enhancer_proxy='http://outbound:8080', enhancer_timeout_s=30))
        primary, external, _ = cfg.candidates()
        self.assertEqual((primary.model, primary.api_key, primary.timeout_s), ('Qwen3.6-35B-A3B', '', 60))
        self.assertEqual((external.model, external.api_key, external.timeout_s), ('first', 'external-key', 30))
        with preprocess._new_pool(primary) as direct, preprocess._new_pool(external) as proxied:
            self.assertIs(type(direct), urllib3.PoolManager)
            self.assertIsInstance(proxied, urllib3.ProxyManager)
        settings = self.private_first(enhancer_base_url='', enhancer_model='', enhancer_primary_model='local_model-local',
                                      enhancer_primary_timeout_s=2)
        self.server.outcomes['local_model-local'] = 'local answer'
        with mock.patch.dict(os.environ, OPENAI_API_KEY='external-key'):
            job, _ = self.run_job(settings=settings)
        self.assertEqual(job.request_metadata['prompt_preprocess']['model'], 'local_model-local')
        self.assertEqual(self.request_log, [(self.server.server_port, '/v1/chat/completions', None, 'local_model-local')])

    def test_endpoint_keys_follow_the_model_in_both_request_orders(self):
        from app import config

        env = {
            'PHANMOVIE_ENHANCER_BASE_URL': self.primary_url,
            'PHANMOVIE_ENHANCER_MODEL': 'external',
            'PHANMOVIE_ENHANCER_API_KEY': 'external-key',
            'PHANMOVIE_ENHANCER_PRIMARY_BASE_URL': self.backup_url,
            'PHANMOVIE_ENHANCER_PRIMARY_MODEL': 'qwen4',
            'PHANMOVIE_ENHANCER_PRIMARY_API_KEY': 'qwen-key',
            'OPENAI_API_KEY': 'unused-key',
        }
        for external_first in (True, False):
            with (
                self.subTest(external_first=external_first),
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(config, '_SETTINGS_SINGLETON', None),
            ):
                os.environ['PHANMOVIE_ENHANCER_EXTERNAL_FIRST'] = str(external_first)
                settings = config.get_settings()
                cfg = preprocess.config_from_settings(settings)
                for key in ('external-key', 'qwen-key'):
                    self.assertNotIn(key, repr(settings))
                    self.assertNotIn(key, repr(cfg))
                self.request_log.clear()
                self.server.outcomes['external'] = 401 if external_first else 'rewritten'
                self.backup.outcomes['qwen4'] = 'rewritten' if external_first else 401
                answer, model = preprocess.enhance_with_model('raw', cfg=cfg)
                expected = [('external', 'Bearer external-key'), ('qwen4', 'Bearer qwen-key')]
                if not external_first:
                    expected.reverse()
                self.assertEqual((answer, model), ('rewritten', expected[-1][0]))
                self.assertEqual([(name, auth) for _, _, auth, name in self.request_log], expected)

    def test_default_gateway_first_replays_input_without_gateway_credentials(self):
        from app.config import Settings

        remote_model, local_model = 'example-remote', 'example-local'
        settings = Settings(enhancer_base_url=self.primary_url, enhancer_model=remote_model, enhancer_api_key='gateway-key',
                            enhancer_primary_base_url=self.backup_url, enhancer_primary_model=local_model)
        frame = Path(self.tmp.name) / 'frame.png'
        frame.write_bytes(b'frame')
        msr = preprocess_msr.MsrReferences((str(frame),), None, frozenset())
        msr_answer = json.dumps({'Image1': 'cat', 'enhanced_prompt': 'Image1 walks.'})
        truncated = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        for pool, media, success, failure in (
            ('ti2vid_two_stages', {'image': str(frame)}, 'better prompt', truncated),
            ('msr_two_stages', {'msr_refs': msr}, msr_answer, '{"enhanced_prompt":"missing Image1"}'),
        ):
            for use_backup in (False, True):
                with self.subTest(pool=pool, use_backup=use_backup):
                    self.request_log.clear()
                    self.server.outcomes[remote_model] = failure if use_backup else success
                    self.backup.outcomes[local_model] = success
                    record = mock.Mock()
                    _, audit = preprocess.run_for_job(pool, 'raw', settings, **media, on_attempt=record)
                    expected = [(self.server.server_port, '/v1/chat/completions', 'Bearer gateway-key', remote_model)]
                    if use_backup:
                        expected.append((self.backup.server_port, '/v1/chat/completions', None, local_model))
                        self.assertEqual(self.server.calls[-1]['messages'], self.backup.calls[-1]['messages'])
                        code = 'E2010' if pool == 'ti2vid_two_stages' else 'E2009'
                        self.assertEqual(record.call_args_list, [mock.call(remote_model, 'failed', code=code),
                                                                 mock.call(local_model, 'succeeded')])
                    else:
                        record.assert_called_once_with(remote_model, 'succeeded')
                    self.assertEqual(self.request_log, expected)
                    self.assertEqual(audit['model'], local_model if use_backup else remote_model)

    def test_primary_environment_overrides_and_timeout_failover(self):
        from app import config

        env = {'PHANMOVIE_ENHANCER_EXTERNAL_FIRST': 'false',
               'PHANMOVIE_ENHANCER_PRIMARY_BASE_URL': self.primary_url,
               'PHANMOVIE_ENHANCER_PRIMARY_MODEL': 'private',
               'PHANMOVIE_ENHANCER_PRIMARY_TIMEOUT_S': '0.2',
               'PHANMOVIE_ENHANCER_BASE_URL': self.backup_url, 'PHANMOVIE_ENHANCER_MODEL': 'first'}
        with mock.patch.object(config, '_SETTINGS_SINGLETON', None), mock.patch.dict(os.environ, env):
            settings = config.get_settings()
        release = threading.Event()
        self.server.outcomes['private'] = lambda handler: release.wait(3)
        try:
            job, _ = self.run_job(settings=settings)
        finally:
            release.set()
        self.assertEqual(settings.enhancer_primary_timeout_s, 0.2)
        self.assertEqual(job.parameters['prompt'], 'backup prompt')
        self.assertEqual([model for _, _, _, model in self.request_log], ['private', 'first'])

    def test_private_model_failure_replays_media_in_external_order_then_recovers(self):
        settings = self.private_first(enhancer_api_key='gateway-key')
        cfg = preprocess.config_from_settings(settings)
        primary = settings.enhancer_primary_model
        self.backup.outcomes.update(first=' ', second='external answer')
        frame = Path(self.tmp.name) / 'frame.png'
        frame.write_bytes(b'frame')
        last = Path(self.tmp.name) / 'last.png'
        last.write_bytes(b'last')
        partial = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        corrupt = partial + b'data: {incomplete}\n\ndata: [DONE]\n\n'
        for failure, images in ((401, {}), (corrupt, {}), (503, {'image': str(frame)}),
                                (partial, {'image': str(frame), 'last_image': str(last)})):
            with self.subTest(failure=failure):
                self.server.outcomes[primary] = failure
                self.request_log.clear()
                record = mock.Mock()
                answer = preprocess.enhance_with_model('raw', cfg=replace(cfg, on_attempt=record), **images)
                self.assertEqual(answer, ('external answer', 'second'))
                self.assertEqual([(auth, model) for _, _, auth, model in self.request_log],
                                 [(None, primary), ('Bearer gateway-key', 'first'), ('Bearer gateway-key', 'second')])
                code = {401: 'E2012', corrupt: 'E2009', 503: 'E2006', partial: 'E2010'}[failure]
                self.assertEqual(record.call_args_list, [mock.call(primary, 'failed', code=code),
                                                        mock.call('first', 'failed', code='E2007'),
                                                        mock.call('second', 'succeeded')])
                for request in self.backup.calls[-2:]:
                    self.assertEqual(request['messages'], self.server.calls[-1]['messages'])
        self.server.outcomes[primary] = 'recovered'
        self.request_log.clear()
        self.assertEqual(list(preprocess.iter_enhance('raw', cfg=cfg)), ['recovered'])
        self.assertEqual(len(self.request_log), 1)

    def test_private_msr_invalid_output_retries_after_business_validation(self):
        settings = self.private_first(enhancer_model='first')
        frame = Path(self.tmp.name) / 'frame.png'
        frame.write_bytes(b'frame')
        valid = {'Image1': 'cat', 'Image2': 'garden', 'enhanced_prompt': 'Image1 walks through Image2.'}
        for auto, invalid in ((False, 'broken JSON'), (False, '{"Image1":"cat"}'),
                              (True, json.dumps({**valid, 'background_image_index': 9}))):
            with self.subTest(auto=auto, invalid=invalid):
                self.server.outcomes[settings.enhancer_primary_model] = invalid
                self.backup.outcomes['first'] = json.dumps({**valid, 'background_image_index': 2} if auto else valid)
                refs = preprocess_msr.MsrReferences((str(frame), str(frame)), None, frozenset(), auto)
                record = mock.Mock()
                _, audit = preprocess.run_for_job('msr_two_stages', 'raw', settings, msr_refs=refs, on_attempt=record)
                self.assertEqual(record.call_args_list, [mock.call(settings.enhancer_primary_model, 'failed', code='E2009'),
                                                        mock.call('first', 'succeeded')])
                self.assertEqual(audit['model'], 'first')
                self.assertEqual(self.server.calls[-1]['messages'], self.backup.calls[-1]['messages'])
                if auto:
                    self.assertEqual(audit['reference_layout']['background_input_index'], 2)

    def test_metrics_write_failure_does_not_retry_a_valid_rewrite(self):
        settings = self.private_first()
        self.server.outcomes[settings.enhancer_primary_model] = 'good answer'
        record = mock.Mock(side_effect=RuntimeError('database unavailable'))
        job, _ = self.run_job(settings=settings, record_attempt=record)
        self.assertEqual(job.parameters['prompt'], 'good answer')
        self.assertFalse(job.request_metadata['prompt_preprocess']['enhancement_fallback'])
        self.assertEqual(len(self.request_log), 1)
        record.assert_called_once_with('dfr_high_quality', settings.enhancer_primary_model, 'succeeded',
                                       code=None, from_model=None)

    def test_csv_preserves_order_and_ignores_empty_entries(self):
        self.assertEqual(self.cfg.models, ('first', 'second', 'third'))
        self.assertFalse(preprocess.EnhancerConfig(base_url='http://test', model=' , , ').configured)
        with self.assertRaises(preprocess.EnhancerNotConfigured):
            preprocess.enhance('raw', cfg=preprocess.EnhancerConfig(model=' , '))

    def test_http_error_tries_next_model_and_stops_on_success(self):
        text, model = preprocess.enhance_with_model('raw', cfg=self.cfg, guidance='guide')
        self.assertEqual((text, model), ('better prompt', 'second'))
        self.assertEqual(self.models_called(), ['first', 'second'])
        self.assertEqual(self.server.calls[0]['messages'], self.server.calls[1]['messages'])
        for call in self.server.calls:
            self.assertNotIn('temperature', call)

    def test_first_success_does_not_request_later_models(self):
        self.server.outcomes['first'] = 'first answer'
        self.assertEqual(preprocess.enhance('raw', cfg=self.cfg), 'first answer')
        self.assertEqual(self.models_called(), ['first'])

    def test_primary_success_skips_backup_and_next_rewrite_starts_at_primary(self):
        for primary, expected in ((503, 'backup prompt'), ('recovered', 'recovered')):
            self.server.outcomes['first'] = primary
            self.assertEqual(preprocess.enhance('raw', cfg=self.multi), expected)
        self.assertEqual(len(self.backup.calls), 1)
        self.assertEqual(self.models_called(), ['first', 'first'])

    def test_retryable_http_status_replays_same_model_media_and_credentials(self):
        image = Path(self.tmp.name) / 'frame.png'
        image.write_bytes(b'frame')
        for code in (429, 503):
            with self.subTest(code=code):
                self.request_log.clear()
                self.server.outcomes['first'] = code
                text, model = preprocess.enhance_with_model(
                    'raw', cfg=self.multi, image=str(image), last_image=str(image))
                self.assertEqual((text, model), ('backup prompt', 'first'))
                self.assertEqual(self.request_log, [
                    (s.server_port, '/v1/chat/completions', 'Bearer test-key', 'first')
                    for s in (self.server, self.backup)])
                self.assertEqual(self.server.calls[-1], self.backup.calls[-1])

    def test_other_http_errors_and_invalid_answers_go_directly_to_next_model(self):
        for first in (400, 401, 404, '', {'choices': 'invalid'}):
            with self.subTest(first=first):
                self.server.outcomes['first'] = first
                self.assertEqual(preprocess.enhance_with_model('raw', cfg=self.multi),
                                 ('better prompt', 'second'))
                self.assertEqual(self.backup.calls, [])

    def test_connection_refused_and_read_timeout_try_backup(self):
        with socket.socket() as unavailable:
            unavailable.bind(('127.0.0.1', 0))  # Reserved port with no listener.
            dead_url = f'http://127.0.0.1:{unavailable.getsockname()[1]}/v1'
            cfg = replace(self.multi, base_url=f'{dead_url},{self.backup_url}')
            self.assertEqual(preprocess.enhance_with_model('raw', cfg=cfg), ('backup prompt', 'first'))
        release = threading.Event()
        self.server.outcomes['first'] = lambda handler: release.wait(3)
        try:
            cfg = replace(self.multi, timeout_s=0.5)
            self.assertEqual(preprocess.enhance_with_model('raw', cfg=cfg), ('backup prompt', 'first'))
        finally:
            release.set()

    def test_interrupted_stream_does_not_leak_before_endpoint_switch(self):
        partial = b'data: {"choices":[{"delta":{"content":"discard me"}}]}\n\n'

        def disconnect(handler):
            handler.send_response(200)
            handler.send_header('Content-Type', 'text/event-stream')
            handler.send_header('Content-Length', str(len(partial) + 100))
            handler.end_headers()
            handler.wfile.write(partial)

        for outcome in (partial, disconnect):
            with self.subTest(outcome=outcome):
                self.server.outcomes['first'] = outcome
                self.assertEqual(list(preprocess.iter_enhance('raw', cfg=replace(self.multi, model='first'))),
                                 ['backup prompt'])

    def test_completed_stream_on_primary_skips_backup(self):
        chunk = b'data: {"choices":[{"delta":{"content":"complete"}}]}\n\n'
        for end in (b'data: [DONE]\n\n', b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'):
            with self.subTest(end=end):
                self.server.outcomes['first'] = chunk + end
                self.assertEqual(list(preprocess.iter_enhance('raw', cfg=self.multi)), ['complete'])
                self.assertEqual(self.backup.calls, [])

    def test_multi_address_stream_validates_before_yielding(self):
        self.server.outcomes['first'] = '  '
        chunks = preprocess.iter_enhance('raw', cfg=replace(self.multi, model='first'))
        with self.assertRaisesRegex(preprocess.PreprocessError, 'empty prompt'):
            next(chunks)
        self.assertEqual(self.backup.calls, [])

    def test_refusal_stops_endpoint_and_model_retries(self):
        # Refusal takes precedence even if the stream ends without a completion event.
        stream = (b'data: {"choices":[{"delta":{"content":"prefix [NS"}}]}\n\n'
                  b'data: {"choices":[{"delta":{"content":"FW] suffix"}}]}\n\n')
        self.cfg = self.multi
        for reply in ('[NSFW]', 'prefix [NSFW] suffix', stream):
            with self.subTest(reply=reply):
                self.request_log.clear()
                self.server.outcomes['first'] = reply
                record = mock.Mock()
                with self.assertLogs('phanmovie_service', 'WARNING') as logs:
                    job, submitted = self.run_job(record_attempt=record)
                self.assertEqual([entry.levelname for entry in logs.records], ['WARNING'])
                self.assertIn('W1001', logs.output[0])
                self.assertNotIn('Traceback', logs.output[0])
                self.assertNotIn('[NSFW]', logs.output[0])
                self.assertEqual([entry[3] for entry in self.request_log], ['first'])
                self.assertFalse(self.backup.calls)
                record.assert_called_once_with('dfr_high_quality', 'first', 'warning', code='W1001', from_model=None)
                self.assertEqual(job.request_metadata['monitoring'], {'code': 'W1001', 'model': 'first'})
                self.assert_rewrite_failure(job, submitted)

    def test_msr_detects_refusal_after_decoding_the_rewrite(self):
        from app.workflows.msr_two_stages import MSRParameters

        image = Path(self.tmp.name) / 'frame.png'
        image.write_bytes(b'frame')
        params = MSRParameters(prompt='raw', reference_images=[str(image)])
        self.server.outcomes['first'] = r'{"Image1":"a cat","enhanced_prompt":"\u005bNSFW\u005d"}'
        record = mock.Mock()
        job, submitted = self.run_job('msr_two_stages', params, record_attempt=record)
        record.assert_called_once_with('msr_two_stages', 'first', 'warning', code='W1001', from_model=None)
        self.assertEqual(self.models_called(), ['first'])
        self.assert_rewrite_failure(job, submitted)

    def test_all_endpoints_exhausted_per_model_before_job_failure(self):
        self.cfg = replace(self.multi,
                           base_url=f' {self.primary_url}/, ,{self.primary_url}/chat/completions,{self.backup_url},',
                           model='first,first,second')
        for server in (self.server, self.backup):
            server.outcomes.update(first=503, second=429)
        record = mock.Mock()
        job, submitted = self.run_job(record_attempt=record)
        self.assert_rewrite_failure(job, submitted)
        self.assertEqual([(port, model) for port, _, _, model in self.request_log],
                         [(s.server_port, m) for m in ('first', 'second') for s in (self.server, self.backup)])
        self.assertEqual(record.call_args_list, [
            mock.call('dfr_high_quality', 'first', 'failed', code='E2006', from_model=None),
            mock.call('dfr_high_quality', 'first', 'failed', code='E2006', from_model=None),
            mock.call('dfr_high_quality', 'second', 'failed', code='E2005', from_model=None),
            mock.call('dfr_high_quality', 'second', 'failed', code='E2005', from_model='first'),
        ])
        self.assertEqual(job.request_metadata['monitoring'], {'code': 'E2005', 'model': 'second'})
        self.assertFalse(replace(self.cfg, base_url=' , , ').configured)

    def test_msr_structured_rewrite_uses_same_model_on_backup(self):
        self.server.outcomes['first'] = b'data: {"choices":[{"delta":{"content":"incomplete"}}]}\n\n'
        self.backup.outcomes['first'] = json.dumps({'Image1': 'a cat', 'enhanced_prompt': 'Image1 sits.'})
        image = Path(self.tmp.name) / 'cat.png'
        image.write_bytes(b'image')
        refs = preprocess_msr.MsrReferences(subject_uris=(str(image),), background_uri=None, audio_slots=frozenset())
        text, info = preprocess_msr.enhance_msr('raw', refs, cfg=self.multi, workflow_name='msr_two_stages')
        self.assertEqual(info['model'], 'first')
        self.assertIn('Image1: a cat', text)
        self.assertTrue(self.server.calls[0]['stream'])
        self.assertEqual(self.server.calls, self.backup.calls)

    def test_empty_and_invalid_content_advance_to_next_model(self):
        self.server.outcomes.update(first='  ', second=['invalid content'], third='valid')
        self.assertEqual(preprocess.enhance('raw', cfg=self.cfg), 'valid')
        self.assertEqual(self.models_called(), ['first', 'second', 'third'])

    def test_reasoning_only_stream_logs_final_usage_and_submits_only_fallback_content(self):
        self.server.outcomes['first'] = (
            b'data: {"choices":[{"delta":{"reasoning_content":"private reasoning"}}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":16384,'
            b'"completion_tokens_details":{"reasoning_tokens":16384}}}\n\n'
            b'data: [DONE]\n\n'
        )
        self.server.outcomes['second'] = (
            b'data: {"choices":[{"delta":{"reasoning_content":"other reasoning"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"final caption"},"finish_reason":"stop"}]}\n\n'
            b'data: [DONE]\n\n'
        )
        with self.assertLogs(preprocess.logger, 'WARNING') as logs:
            job, submitted = self.run_job()
        self.assertEqual(submitted, [job.id])
        self.assertEqual(job.parameters['prompt'], 'final caption')
        self.assertEqual(job.request_metadata['prompt_preprocess']['enhanced_prompt'], 'final caption')
        for call in self.server.calls:
            self.assertEqual(call['max_tokens'], 16384)
            self.assertEqual(call['stream_options'], {'include_usage': True})
        warning = '\n'.join(logs.output)
        for field in ('empty prompt', 'finish_reason=length', 'max_tokens=16384', 'prompt_tokens=42',
                      'completion_tokens=16384', 'reasoning_tokens=16384', 'saw_reasoning=True'):
            self.assertIn(field, warning)
        self.assertNotIn('private reasoning', warning)

    def test_length_is_only_an_error_when_validation_fails(self):
        self.cfg = replace(self.cfg, model='first')
        for text, reason, expected in (('complete', 'length', None), ('', 'length', 'E2008'),
                                       ('', 'stop', 'E2007'), ('[NSFW]', 'length', 'W1001')):
            with self.subTest(text=text, reason=reason):
                self.server.outcomes['first'] = {'choices': [{'message': {'content': text}, 'finish_reason': reason}]}
                job, submitted = self.run_job()
                if expected:
                    self.assert_rewrite_failure(job, submitted)
                    self.assertEqual(job.request_metadata['monitoring'], {'code': expected, 'model': 'first'})
                else:
                    self.assertEqual(submitted, [job.id])
                    self.assertNotIn('monitoring', job.request_metadata)

    def test_transport_timeout_advances_to_next_model(self):
        import urllib3
        original = preprocess._open_stream
        attempted = []

        def open_stream(pool, cfg, payload, url):
            attempted.append(payload['model'])
            if cfg.model == 'first':
                raise urllib3.exceptions.ReadTimeoutError(None, cfg.chat_url, 'timeout')
            return original(pool, cfg, payload, url)

        with mock.patch.object(preprocess, '_open_stream', side_effect=open_stream):
            self.assertEqual(preprocess.enhance('raw', cfg=self.cfg), 'better prompt')
        self.assertEqual(attempted, ['first', 'second'])

    def test_malformed_chat_envelope_advances_to_next_model(self):
        self.server.outcomes['first'] = {'choices': {'unexpected': 'object'}}
        self.assertEqual(preprocess.enhance('raw', cfg=self.cfg), 'better prompt')
        self.assertEqual(self.models_called(), ['first', 'second'])

    def test_failed_partial_stream_never_leaks_into_next_answer(self):
        self.server.outcomes['first'] = (
            b'data: {"choices":[{"delta":{"content":"discard me"}}]}\n\n'
            b'data: {"error":{"message":"stream failed"}}\n\n'
        )
        self.assertEqual(list(preprocess.iter_enhance('raw', cfg=self.cfg)), ['better prompt'])
        self.assertEqual(self.models_called(), ['first', 'second'])

    def test_single_model_still_streams_deltas(self):
        self.server.outcomes['first'] = (
            b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
            b'data: [DONE]\n\n'
        )
        cfg = replace(self.cfg, model=' first ')
        self.assertEqual(list(preprocess.iter_enhance('raw', cfg=cfg)), ['hello ', 'world'])
        self.assertEqual(self.models_called(), ['first'])

    def test_msr_retries_both_json_and_required_field_validation(self):
        self.server.outcomes.update(
            first={'choices': [{'message': {'content': 'not JSON', 'reasoning_content': 'private reasoning'},
                                'finish_reason': 'length'}],
                   'usage': {'completion_tokens': 123, 'completion_tokens_details': {'reasoning_tokens': 120}}},
            second=json.dumps({'enhanced_prompt': 'missing image'}),
            third={'choices': [{'message': {'reasoning_content': 'other reasoning', 'content': json.dumps(
                {'Image1': 'a cat', 'enhanced_prompt': 'Image1 sits.'})}}]},
        )
        image = Path(self.tmp.name) / 'cat.png'
        image.write_bytes(b'image')
        refs = preprocess_msr.MsrReferences(
            subject_uris=(str(image),), background_uri=None, audio_slots=frozenset())
        with mock.patch.object(preprocess_msr, 'image_to_data_url', wraps=preprocess.image_to_data_url) as read, \
             self.assertLogs(preprocess.logger, 'WARNING') as logs:
            text, info = preprocess_msr.enhance_msr('raw', refs, cfg=self.cfg, workflow_name='msr_two_stages')
        self.assertEqual(read.call_count, 1)
        self.assertEqual(self.models_called(), ['first', 'second', 'third'])
        self.assertEqual(info['model'], 'third')
        self.assertEqual(text, 'Image1: a cat\n\nImage1 sits.')
        self.assertEqual(self.server.calls[0]['stream_options'], {'include_usage': True})
        self.assertIn('finish_reason=length', logs.output[0])
        self.assertIn('reasoning_tokens=120', logs.output[0])
        self.assertNotIn('private reasoning', logs.output[0])
        self.assertIn('reasoning_tokens=unknown', logs.output[1])

    def test_all_models_failed_error_names_each_attempt(self):
        self.server.outcomes.update(first=503, second='', third=429)
        with self.assertRaises(preprocess.PreprocessError) as ctx:
            preprocess.enhance('raw', cfg=self.cfg)
        self.assertEqual(self.models_called(), ['first', 'second', 'third'])
        for name in self.cfg.models:
            self.assertIn(name + ':', str(ctx.exception))

    def test_generation_fails_only_after_all_models_failed(self):
        self.server.outcomes.update(first=503, second='', third=429)
        job, submitted = self.run_job()
        self.assertEqual(self.models_called(), ['first', 'second', 'third'])
        self.assert_rewrite_failure(job, submitted)

    def test_generation_audit_records_selected_model_without_fallback(self):
        job, submitted = self.run_job()
        self.assertEqual(self.models_called(), ['first', 'second'])
        self.assertEqual(submitted, [job.id])
        self.assertEqual(job.parameters['prompt'], 'better prompt')
        audit = job.request_metadata['prompt_preprocess']
        self.assertEqual(audit['model'], 'second')
        self.assertFalse(audit['enhancement_fallback'])

    def test_single_internal_model_connection_failure_blocks_submission(self):
        with socket.socket() as unavailable:
            unavailable.bind(('127.0.0.1', 0))
            self.cfg = replace(self.cfg, model='Qwen3.6-35B-A3B',
                               base_url=f'http://127.0.0.1:{unavailable.getsockname()[1]}/v1')
            with mock.patch.object(preprocess, '_open_stream', wraps=preprocess._open_stream) as request:
                job, submitted = self.run_job()
        self.assertEqual([call.args[3] for call in request.call_args_list], [self.cfg.chat_url])
        self.assert_rewrite_failure(job, submitted)

    def test_connection_refused_is_not_a_connect_timeout(self):
        # A reserved local port may time out instead of returning ECONNREFUSED.
        self.cfg = replace(self.cfg, model='first')
        with mock.patch('urllib3.util.connection.create_connection', side_effect=ConnectionRefusedError()):
            job, submitted = self.run_job()
        self.assert_rewrite_failure(job, submitted)
        self.assertEqual(job.request_metadata['monitoring']['code'], 'E2011')

    def test_single_internal_model_invalid_msr_blocks_submission(self):
        from app.workflows.msr_two_stages import MSRParameters

        self.cfg = replace(self.cfg, model='Qwen3.6-35B-A3B')
        self.server.outcomes[self.cfg.model] = '{"enhanced_prompt":"missing Image1"}'
        image = Path(self.tmp.name) / 'frame.png'
        image.write_bytes(b'frame')
        params = MSRParameters(prompt='raw', reference_images=[str(image)])
        with mock.patch.dict(os.environ, OPENAI_API_KEY=''):
            job, submitted = self.run_job('msr_two_stages', params)
        self.assertEqual(self.request_log, [
            (self.server.server_port, '/v1/chat/completions', None, self.cfg.model)])
        self.assert_rewrite_failure(job, submitted)

    def assert_rewrite_failure(self, job, submitted):
        self.assertEqual(submitted, [])
        self.assertEqual(job.status, 'failed')
        self.assertEqual(job.error, {'code': 'server_error', 'message': '输入内容不合法，请修改提示词后重试'})
        self.assertFalse(job.request_metadata['prompt_preprocess']['enhancement_fallback'])

    def run_job(self, name='dfr_high_quality', parameters=None, *, settings=None, record_attempt=None):
        from phanmovie_service.job_preprocess import preprocess_then_submit
        from app.workflows.base import WorkflowParameters

        store = JobStore()
        parameters = parameters or WorkflowParameters(prompt='raw')
        params = parameters.model_dump(mode='json')
        job = store.create(workflow_name=name, parameters=params, output_root=self.tmp.name)
        store.set_stage(job.id, 'preprocessing')
        submitted = []
        settings = settings or SimpleNamespace(enhancer_base_url=self.cfg.base_url, enhancer_model=self.cfg.model)
        workflow = SimpleNamespace(parameters_class=type(parameters), name=name)
        preprocess_then_submit(job.id, name, params, settings=settings,
                                job_store=store, workflow=workflow, record_attempt=record_attempt,
                                supervisor_fn=lambda: SimpleNamespace(submit=lambda j: submitted.append(j.id)))
        return job, submitted
