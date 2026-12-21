"""CPU tests of resident GPU scheduling, the worker protocol and MP4 validation."""

from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest import TestCase, mock

from app.config import Settings
from app.jobs import JobStore
from phanmovie_executor.pool_supervisor import PoolSupervisor
from phanmovie_executor.shared_dev_supervisor import SharedDevSupervisor
from phanmovie_executor.supervisor import Supervisor
from phanmovie_executor.worker.messages import JobMessage


FAKE_WORKER = """
import os
from pathlib import Path
import shutil
import sys
import time
import types

from phanmovie_executor.pipelines.msr.run import _write_stage
from phanmovie_executor.worker import resident


class Pipeline:
    decode_device = "cuda:1"

    def __init__(self, args):
        pass

    def run(self, args, work_dir):
        argv = args.argv
        name = argv[argv.index("--prompt") + 1]
        output = Path(argv[argv.index("--output-path") + 1])
        root = output.parent
        _write_stage(work_dir)("stage_1")
        print("Running denoising loop (4 steps)")
        print("2/4 [", flush=True)
        marker = root / (name + ".starting")
        marker.write_text(os.environ["CUDA_VISIBLE_DEVICES"] + ":" + str(os.getpid()))
        marker.rename(root / (name + ".started"))
        if name == "timeout":
            time.sleep(60)
        if name.startswith("hold-"):
            while not (root / (name + ".release")).exists():
                time.sleep(0.01)
        if name == "bad-video":
            output.write_bytes(b"invalid MP4")
        else:
            shutil.copyfile(root / "fixture.mp4", output)


module = types.ModuleType("phanmovie_executor.pipelines.resident_two_stages")
module.ResidentTwoStages = Pipeline
module.parse_args = lambda argv, path: types.SimpleNamespace(argv=argv, diffvae_optimization=None)
sys.modules[module.__name__] = module
resident._trim_decode_cache = lambda _: None
resident.main(int(sys.argv[1]))
"""


class SharedDevTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = JobStore(output_root=self.root)

    def supervisor(self, gpu_ids="0,1", timeout=15):
        supervisor = SharedDevSupervisor(Settings(
            execution_mode="dual_gpu_shared_dev", gpu_ids=gpu_ids,
            output_dir=str(self.root), ltx_timeout=timeout,
        ), self.store)
        self.addCleanup(supervisor.shutdown, grace=0.5)
        return supervisor

    def submit(self, supervisor, prompt, **parameters):
        job = self.store.create(
            workflow_name="ti2vid_two_stages",
            parameters=dict(prompt=prompt, height=256, width=448, seconds=1, fps=24, **parameters),
            output_root=self.root,
        )
        supervisor.submit(job)
        return job.id

    def started(self, name):
        return self.root / f"{name}.started"

    def wait_for(self, predicate):
        deadline = time.monotonic() + 12
        while not predicate():
            self.assertLess(time.monotonic(), deadline, "condition was not reached")
            time.sleep(0.01)

    def fake_resident_worker(self):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg and ffprobe required")
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1",
            "-c:v", "mpeg4", "-c:a", "aac", str(self.root / "fixture.mp4"),
        ], check=True, capture_output=True, timeout=10)
        popen = subprocess.Popen

        def spawn(argv, **kwargs):
            if argv[:3] == [sys.executable, "-m", "phanmovie_executor.worker.resident"]:
                argv = [sys.executable, "-c", FAKE_WORKER, argv[-1]]
            return popen(argv, **kwargs)

        return mock.patch("phanmovie_executor.shared_dev_supervisor.subprocess.Popen", side_effect=spawn)

    def test_four_pairs_share_fifo_and_keep_workers_warm(self):
        supervisor = self.supervisor("3,0,7,4,2,6,5,1")
        names = [f"hold-{i}" for i in range(5)]
        ids = [self.submit(supervisor, name) for name in names]
        with self.fake_resident_worker():
            supervisor.start()
            try:
                self.wait_for(lambda: all(self.started(name).exists() for name in names[:4]))
                assignments = [self.started(name).read_text() for name in names[:4]]
                self.assertEqual({item.split(":")[0] for item in assignments}, {"3,0", "7,4", "2,6", "5,1"})
                self.assertEqual(len({item.split(":")[1] for item in assignments}), 4)
                self.assertEqual(sum(supervisor.queue_depths().values()), 1)
                self.assertEqual(supervisor.worker_states(), dict.fromkeys(range(8), "busy"))
                self.wait_for(lambda: all(self.store.get(job_id).progress > 0 for job_id in ids[:4]))

                (self.root / f"{names[0]}.release").touch()
                self.wait_for(lambda: self.started(names[-1]).exists())
                self.assertEqual(self.started(names[-1]).read_text(), assignments[0])
                self.assertEqual(self.store.get(ids[0]).status, "completed")
                for name in names[1:]:
                    (self.root / f"{name}.release").touch()
                self.wait_for(lambda: all(self.store.get(job_id).status == "completed" for job_id in ids))
                for job_id, assignment in zip(ids, assignments + assignments[:1], strict=True):
                    metadata = self.store.get(job_id).artifacts["metadata"]
                    self.assertEqual(metadata["gpu_indices"], list(map(int, assignment.split(":")[0].split(","))))
            finally:
                for name in names:
                    (self.root / f"{name}.release").touch()
                supervisor.shutdown()

    def test_timeout_and_invalid_mp4_fail_then_pair_resumes(self):
        supervisor = self.supervisor(timeout=2)
        names = ("timeout", "bad-video", "recovery")
        ids = [self.submit(supervisor, name) for name in names]
        with self.fake_resident_worker():
            supervisor.start()
            try:
                self.wait_for(lambda: self.store.get(ids[-1]).status in {"completed", "failed"})
            finally:
                supervisor.shutdown()
        timed_out, invalid, recovered = map(self.store.get, ids)
        self.assertEqual(timed_out.status, "failed")
        self.assertIn("LTX_TIMEOUT", timed_out.error["message"])
        self.assertEqual(timed_out.request_metadata["monitoring"]["code"], "E4002")
        self.assertEqual(invalid.status, "failed")
        self.assertIn("invalid video output", invalid.error["message"])
        self.assertEqual(invalid.request_metadata["monitoring"]["code"], "E4004")
        self.assertEqual(recovered.status, "completed", recovered.error)
        self.assertEqual(len({self.started(name).read_text() for name in names}), 3)

    def test_last_frame_uses_existing_cli_on_first_gpu(self):
        supervisor = self.supervisor("3,1")
        self.submit(supervisor, "first and last", image="/first.png", last_image="/last.png")
        msg = supervisor._shared_queue.get_nowait()
        with mock.patch.object(Supervisor, "_execute_job_on_gpu", return_value={}) as run:
            self.assertEqual(supervisor._execute_job_on_gpu(3, msg), {})
        gpu, passed = run.call_args.args
        self.assertEqual((gpu, passed), (3, msg))
        self.assertGreater(run.call_args.kwargs["deadline"], time.monotonic())

    def test_invalid_gpu_groups_rejected(self):
        for gpu_ids in ("0,1,2", "0,0", "-1,0"):
            with self.subTest(gpu_ids=gpu_ids):
                with self.assertRaisesRegex(ValueError, "even number of distinct nonnegative"):
                    self.supervisor(gpu_ids)

    def test_named_pools_close_resident_before_starting_one_shot_on_first_gpu(self):
        for workflow in ("ti2vid_two_stages", "dfr_high_quality", "msr_two_stages", "dfr_msr"):
            with self.subTest(workflow=workflow):
                settings = Settings(pool=workflow, gpu_ids="3,1", execution_mode="dual_gpu_shared_dev")
                runner = PoolSupervisor(settings, self.store)
                self.addCleanup(runner.shutdown)
                proc = mock.Mock()
                runner._lane.resident_proc = proc
                params = {"last_image": "end.png"} if workflow == "ti2vid_two_stages" else {}
                msg = JobMessage("test", workflow, params, str(self.root), str(self.root))

                def run(gpu, job, *, deadline):
                    self.assertEqual(gpu, 3)
                    self.assertIs(job, msg)
                    self.assertIsNone(runner._lane.resident_proc)
                    terminate.assert_called_once_with(proc)
                    return {"ok": True}

                with mock.patch.object(runner, "_terminate_process_group") as terminate, \
                        mock.patch.object(Supervisor, "_execute_job_on_gpu", side_effect=run):
                    self.assertEqual(runner._execute_job_on_gpu(3, msg), {"ok": True})

    def test_named_pair_is_ready_cold_and_keeps_gpu_order(self):
        from phanmovie_executor.executor import Executor

        settings = Settings(pool="ti2vid_two_stages", execution_mode="dual_gpu_shared_dev",
                            gpu_ids="6,2", output_dir=str(self.root))
        with mock.patch("phanmovie_executor.shared_dev_supervisor.subprocess.Popen") as spawn:
            engine = Executor(settings, mock.Mock())
            self.addCleanup(engine.runner.shutdown)
            self.assertEqual(engine.runner._lane.gpu_ids, (6, 2))
            self.assertTrue(engine.health()["ready"])
            self.assertFalse(engine.health()["warmed"])
            self.assertEqual(engine.health()["process_starts"], 0)
            self.assertIsNone(engine.health()["worker_pid"])
            spawn.assert_not_called()
        for ids in ("0", "0,1,2", "0,1,2,3", "0,0"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                Executor(replace(settings, gpu_ids=ids), mock.Mock())
