"""CPU-only failure/timeout tests, including real child groups and MP4 decoding."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest import TestCase, mock

from app.config import Settings, get_settings, reset_settings_cache
from app.jobs import JobStore
from phanmovie_executor.supervisor import Supervisor
from phanmovie_executor.worker.messages import JobMessage


class TimeoutConfigTests(TestCase):
    def test_default_dotenv_and_environment_override(self):
        with tempfile.TemporaryDirectory() as directory:
            env = Path(directory) / '.env'
            env.write_text('LTX_TIMEOUT=12.5\n')
            with mock.patch.dict(os.environ, {'PHANMOVIE_ENV_FILE': str(env)}, clear=True):
                self.addCleanup(reset_settings_cache)
                reset_settings_cache()
                self.assertEqual(Settings().ltx_timeout, 3600)
                self.assertEqual(get_settings().ltx_timeout, 12.5)
                with mock.patch.dict(os.environ, {'LTX_TIMEOUT': '25'}):
                    self.assertEqual(get_settings(reload=True).ltx_timeout, 25)

    def test_invalid_timeout_rejected_at_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            for value in ('0', '-1', 'nan', 'inf', 'bad'):
                with self.subTest(value=value), mock.patch.dict(os.environ, {
                    'PHANMOVIE_ENV_FILE': str(Path(directory) / 'absent'),
                    'LTX_TIMEOUT': value,
                }, clear=True):
                    self.addCleanup(reset_settings_cache)
                    with self.assertRaisesRegex(ValueError, 'LTX_TIMEOUT'):
                        get_settings(reload=True)


class _SupervisorFixture(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = JobStore(output_root=self.tmp.name)
        self.supervisor = Supervisor(Settings(output_dir=self.tmp.name), self.store)

    def message(self, **parameters):
        job = self.store.create(workflow_name='ti2vid_two_stages',
                                parameters={'prompt': 'cat', **parameters},
                                output_root=self.tmp.name)
        return JobMessage(job.id, job.workflow_name, job.parameters, job.output_dir, job.work_dir)

    def assert_failed(self, msg, text):
        job = self.store.get(msg.job_id)
        self.assertEqual(job.status, 'failed')
        self.assertIsNone(job.stage)
        self.assertIn(text, job.error['message'])
        restored = json.loads((self.root / (msg.job_id + '.json')).read_text())
        self.assertEqual(restored['status'], 'failed')
        lane = self.supervisor._lanes[0]
        self.assertIsNone(lane.current_proc)
        self.assertIsNone(lane.current_job_id)


class SupervisorFailureTests(_SupervisorFixture):
    def test_snapshot_and_log_directory_errors_are_failed(self):
        for target, error in (
            ('phanmovie_executor.supervisor._settings_snapshot', ValueError('bad sigma schedule')),
            ('phanmovie_executor.supervisor.os.makedirs', PermissionError('directory denied')),
        ):
            with self.subTest(target=target):
                msg = self.message()
                with mock.patch(target, side_effect=error):
                    self.supervisor._run_job_on_gpu(0, msg)
                self.assert_failed(msg, str(error))

    def test_dispatcher_survives_failure_and_processes_next_job(self):
        first, second = self.message(), self.message()
        lane = self.supervisor._lanes[0]
        for item in (first, second, None):
            lane.queue.put(item)
        with mock.patch.object(self.supervisor, '_execute_job_on_gpu', side_effect=[
            RuntimeError('first task failed'), {'video_path': 'second.mp4'},
        ]):
            self.supervisor._dispatch_loop(0)
        self.assert_failed(first, 'first task failed')
        self.assertEqual(self.store.get(second.job_id).status, 'completed')

    def test_dispatcher_last_resort_guard(self):
        first, second = self.message(), self.message()
        lane = self.supervisor._lanes[0]
        for item in (first, second, None):
            lane.queue.put(item)
        with mock.patch.object(self.supervisor, '_run_job_on_gpu', side_effect=[
            RuntimeError('unexpected wrapper failure'), None,
        ]) as run:
            self.supervisor._dispatch_loop(0)
        self.assert_failed(first, 'unexpected wrapper failure')
        self.assertEqual(run.call_count, 2)

    def test_nonzero_exit_is_failed_even_with_nonempty_mp4(self):
        msg = self.message()
        (self.root / (msg.job_id + '.mp4')).write_bytes(b'partial video')
        proc = mock.Mock()
        with mock.patch('phanmovie_executor.supervisor.subprocess.Popen', return_value=proc), \
             mock.patch.object(self.supervisor, '_wait_with_stage_mirror', return_value=1), \
             mock.patch.object(self.supervisor, '_terminate_process_group') as cleanup:
            self.supervisor._run_job_on_gpu(0, msg)
        cleanup.assert_called_once_with(proc)
        self.assert_failed(msg, 'rc=1')
        self.assertEqual(self.store.get(msg.job_id).request_metadata['monitoring']['code'], 'E4003')

    def test_output_stat_error_becomes_failed(self):
        msg = self.message()
        with mock.patch('phanmovie_executor.supervisor.subprocess.Popen'), \
             mock.patch.object(self.supervisor, '_wait_with_stage_mirror', return_value=0), \
             mock.patch.object(self.supervisor, '_terminate_process_group'), \
             mock.patch.object(self.supervisor, '_validate_output'), \
             mock.patch('phanmovie_executor.supervisor.os.path.getsize', side_effect=OSError('stat failed')):
            self.supervisor._run_job_on_gpu(0, msg)
        self.assert_failed(msg, 'stat failed')
        self.assertEqual(self.store.get(msg.job_id).request_metadata['monitoring']['code'], 'E5001')

    def test_validation_error_is_failed_and_v3_reports_it(self):
        from app.server import create_app
        msg = self.message()
        with mock.patch('phanmovie_executor.supervisor.subprocess.Popen'), \
             mock.patch.object(self.supervisor, '_wait_with_stage_mirror', return_value=0), \
             mock.patch.object(self.supervisor, '_terminate_process_group'), \
             mock.patch.object(self.supervisor, '_validate_output', side_effect=ValueError('corrupt MP4')):
            self.supervisor._run_job_on_gpu(0, msg)
        with mock.patch('app.server.get_settings', return_value=self.supervisor._settings):
            app = create_app(start_workers=False)
        app.extensions['job_store'] = self.store
        response = app.test_client().get('/api/v3/contents/generations/tasks/' + msg.job_id)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['status'], 'failed')
        self.assertEqual(self.store.get(msg.job_id).request_metadata['monitoring']['code'], 'E4004')
        self.assertEqual(response.json['error'], {
            'code': 'server_error', 'message': 'corrupt MP4',
        })

    def test_real_timeout_kills_runner_and_its_child_then_queue_continues(self):
        self.supervisor._settings = Settings(output_dir=self.tmp.name, ltx_timeout=1.5)
        first, second = self.message(), self.message()
        pid_file = self.root / 'child.pid'
        # The inference child ignores TERM; cleanup must escalate to group KILL.
        child = 'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'
        script = self.root / 'runner.py'
        script.write_text(
            'import subprocess,sys,time\n'
            'sys.stdin.buffer.read()\n'
            f'p=subprocess.Popen([sys.executable,"-c",{child!r}])\n'
            f'open({str(pid_file)!r},"w").write(str(p.pid))\n'
            'time.sleep(60)\n'
        )
        popen = subprocess.Popen
        spawned = []

        def spawn(argv, **kwargs):
            proc = popen([sys.executable, str(script)], **kwargs)
            spawned.append(proc)
            self.addCleanup(self.supervisor._terminate_process_group, proc)
            return proc

        execute = self.supervisor._execute_job_on_gpu

        def execute_next(gpu, msg):
            if msg.job_id == first.job_id:
                return execute(gpu, msg)
            return {'video_path': 'second.mp4'}

        for item in (first, second, None):
            self.supervisor._lanes[0].queue.put(item)
        started = time.monotonic()
        with mock.patch('phanmovie_executor.supervisor.subprocess.Popen', side_effect=spawn), \
             mock.patch.object(self.supervisor, '_execute_job_on_gpu', side_effect=execute_next):
            self.supervisor._dispatch_loop(0)
        self.assertLess(time.monotonic() - started, 8)
        self.assert_failed(first, 'LTX_TIMEOUT=1.5s')
        self.assertEqual(self.store.get(first.job_id).request_metadata['monitoring']['code'], 'E4002')
        self.assertIsNotNone(spawned[0].returncode)
        self.assertTrue(pid_file.exists(), 'inference child was not started')
        pid = int(pid_file.read_text())
        # An orphan may briefly remain as a zombie; it no longer executes or owns CUDA.
        for _ in range(100):
            stat = Path(f'/proc/{pid}/stat')
            if not stat.exists() or stat.read_text().split()[2] == 'Z':
                break
            time.sleep(0.01)
        else:
            self.fail('inference child survived timeout cleanup')
        self.assertEqual(self.store.get(second.job_id).status, 'completed')

    def test_blocked_payload_write_is_also_bounded(self):
        self.supervisor._settings = Settings(output_dir=self.tmp.name, ltx_timeout=0.3)
        msg = self.message(prompt='x' * 400000)
        popen = subprocess.Popen
        spawned = []

        def spawn(argv, **kwargs):
            proc = popen([sys.executable, '-c', 'import time; time.sleep(60)'], **kwargs)
            spawned.append(proc)
            self.addCleanup(self.supervisor._terminate_process_group, proc)
            return proc

        with mock.patch('phanmovie_executor.supervisor.subprocess.Popen', side_effect=spawn):
            self.supervisor._run_job_on_gpu(0, msg)
        self.assert_failed(msg, 'LTX_TIMEOUT=0.3s')
        self.assertIsNotNone(spawned[0].returncode)


class OutputValidationTests(_SupervisorFixture):
    def setUp(self):
        super().setUp()
        if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
            self.skipTest('ffmpeg and ffprobe required')

    def video(self, path):
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
            'testsrc2=size=64x64:rate=24', '-f', 'lavfi', '-i', 'sine=frequency=440',
            '-t', '1', '-c:v', 'mpeg4', '-c:a', 'aac', '-movflags', '+faststart', str(path),
        ], check=True, capture_output=True, timeout=15)

    def validate(self, path, **params):
        self.supervisor._validate_output(str(path), self.message(**params), deadline=time.monotonic() + 15)

    def test_valid_av_file_passes_full_decode(self):
        path = self.root / 'valid.mp4'
        self.video(path)
        self.validate(path, seconds=1, fps=24)

    def test_successful_child_is_validated_before_job_completes(self):
        path = self.root / 'valid.mp4'
        self.video(path)
        msg = self.message(seconds=1, fps=24)
        target = self.root / (msg.job_id + '.mp4')
        script = self.root / 'success.py'
        script.write_text('import sys,shutil\nsys.stdin.buffer.read()\n'
                          f'shutil.copyfile({str(path)!r}, {str(target)!r})\n')
        popen = subprocess.Popen

        def spawn(argv, **kwargs):
            if argv[:3] == [sys.executable, '-m', 'phanmovie_executor.worker.cli_runner']:
                return popen([sys.executable, str(script)], **kwargs)
            return popen(argv, **kwargs)

        with mock.patch('phanmovie_executor.supervisor.subprocess.Popen', side_effect=spawn):
            self.supervisor._run_job_on_gpu(0, msg)
        job = self.store.get(msg.job_id)
        self.assertEqual(job.status, 'completed', job.error)
        self.assertEqual(job.progress, 100)
        self.assertIsNone(job.stage)
        self.assertEqual(job.artifacts['metadata']['cli_rc'], 0)

    def test_empty_missing_garbage_and_truncated_files_rejected(self):
        path = self.root / 'bad.mp4'
        for blob in (None, b'', b'x' * 128):
            with self.subTest(blob=blob):
                if blob is not None:
                    path.write_bytes(blob)
                with self.assertRaises(ValueError):
                    self.validate(path)
        path.unlink()
        self.video(path)
        blob = path.read_bytes()
        path.write_bytes(blob[:len(blob) // 2])
        with self.assertRaises(ValueError):
            self.validate(path, seconds=1)

    def test_playable_but_short_video_rejected(self):
        path = self.root / 'short.mp4'
        self.video(path)
        with self.assertRaisesRegex(ValueError, 'shorter than expected'):
            self.validate(path, seconds=5)

    def test_audio_only_rejected(self):
        path = self.root / 'audio.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                        'sine=frequency=440', '-t', '1', '-c:a', 'aac', str(path)],
                       check=True, capture_output=True, timeout=15)
        with self.assertRaisesRegex(ValueError, 'no video stream'):
            self.validate(path)

    def test_validation_uses_remaining_inference_budget(self):
        path = self.root / 'valid.mp4'
        self.video(path)
        with self.assertRaisesRegex(TimeoutError, 'LTX_TIMEOUT'):
            self.supervisor._validate_output(str(path), self.message(), deadline=time.monotonic() - 1)
        with mock.patch('phanmovie_executor.supervisor.subprocess.run', side_effect=subprocess.TimeoutExpired('ffprobe', 1)):
            with self.assertRaisesRegex(TimeoutError, 'LTX_TIMEOUT'):
                self.validate(path)
