"""Run against a disposable schema in a real PostgreSQL database."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from werkzeug.serving import make_server

from app.config import Settings
from app.workflows import discover_workflows


class DatabasePoolConfigTest(unittest.TestCase):
    def test_role_defaults_and_overrides_reach_the_pool(self):
        from app.cluster.store import Store

        size = "PHANMOVIE_DB_POOL_MAX_SIZE"
        idle = "PHANMOVIE_DB_POOL_MAX_IDLE_SECONDS"
        cases = [
            ("executor", {}, (1, 1, 15)), ("schedule", {}, (0, 2, 15)),
            ("prepare", {}, (0, 2, 15)), ("api", {}, (0, 4, 15)),
            ("migrate", {}, (0, 8, 15)),
            ("executor", {size: "3"}, (1, 3, 15)),
            ("executor", {size: '{"executor":2}', idle: "30"}, (1, 2, 30)),
            ("api", {idle: "60"}, (0, 4, 60)),
            ("api", {size: '{"api":6}', idle: "30"}, (0, 6, 30)),
            ("prepare", {size: '{"api":6}'}, (0, 2, 15)),
        ]
        for role, env, expected in cases:
            with self.subTest(role=role, env=env), patch.dict(
                os.environ, {"PHANMOVIE_DATABASE_URL": "", **env}, clear=True
            ), patch("app.cluster.store.ConnectionPool") as pool:
                Store(Settings(), role=role)
                options = pool.call_args.kwargs
                self.assertEqual((options["min_size"], options["max_size"], options["max_idle"]), expected)

    def test_invalid_overrides_name_the_variable(self):
        from app.cluster.store import Store

        invalid = {
            "PHANMOVIE_DB_POOL_MAX_SIZE": (
                "", "0", "-1", "true", "1.5", "[]", "{", '{"api":0}',
                '{"prepare":"2"}', '{"schedule":false}', '{"typo":4}',
            ),
            "PHANMOVIE_DB_POOL_MAX_IDLE_SECONDS": ("", "0", "-1", "1.5", "abc"),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), patch.dict(
                    os.environ, {name: value}, clear=True
                ), self.assertRaisesRegex(ValueError, name):
                    Store(Settings(), role="executor")


class ExecutorAddressTest(unittest.TestCase):
    def test_scheduler_advertises_the_pod_ip_or_explicit_executor_url(self):
        from phanmovie_service.scheduler import Scheduler

        for env, expected in [
            ({"POD_IP": "192.0.2.4"}, "http://192.0.2.4:8100"),
            ({"POD_IP": "fd00::2"}, "http://[fd00::2]:8100"),
            ({"POD_IP": "192.0.2.4", "PHANMOVIE_EXECUTOR_URL": "http://gpu-a:8100/"}, "http://gpu-a:8100"),
        ]:
            with self.subTest(env=env), patch.dict(os.environ, {"PHANMOVIE_INTERNAL_TOKEN": "qa", **env}, clear=True):
                scheduler = Scheduler(SimpleNamespace(seconds=30))
                self.addCleanup(scheduler.client.close)
                self.assertEqual(scheduler.backend, expected)


@unittest.skipUnless(
    os.getenv("PHANMOVIE_TEST_DATABASE_URL"), "requires a PostgreSQL test database"
)
class ClusterTest(unittest.TestCase):
    def setUp(self):
        from phanmovie_service.scheduler import Scheduler
        from phanmovie_executor.executor import create_executor
        from phanmovie_service.service import api

        self.dsn = os.environ["PHANMOVIE_TEST_DATABASE_URL"]
        self.schema = "test_" + uuid4().hex
        with psycopg.connect(self.dsn) as conn:
            conn.execute(
                sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema))
            )
        self.addCleanup(self.drop_schema)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = replace(Settings(), output_dir=self.tmp.name)
        env = patch.dict(
            os.environ,
            {
                "PHANMOVIE_DATABASE_URL": make_conninfo(
                    self.dsn, options="-c search_path=" + self.schema
                ),
                "PHANMOVIE_INTERNAL_TOKEN": "qa",
                "PHANMOVIE_LEASE_SECONDS": "6",
                "PHANMOVIE_POLL_SECONDS": ".05",
                "PHANMOVIE_MAX_ATTEMPTS": "2",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        with patch("phanmovie_service.service.get_settings", return_value=self.cfg):
            app = api()
        self.store = app.extensions["job_store"]
        self.addCleanup(self.store.pool.close)
        self.ex = create_executor(self.cfg, self.store)
        self.http = make_server("127.0.0.1", 0, self.ex, threaded=True)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        os.environ["PHANMOVIE_EXECUTOR_URL"] = (
            f"http://127.0.0.1:{self.http.server_port}"
        )
        self.scheduler = Scheduler(self.store)
        self.addCleanup(self.scheduler.client.close)
        self.api = app.test_client()
        self.tasks = "/api/v3/contents/generations/tasks"
        self.request = {
            "model": "phan-m1",
            "content": [{"type": "text", "text": "A cat."}],
            "parameters": {"preprocess_prompt": False},
            "seed": 7,
        }

    def drop_schema(self):
        with psycopg.connect(self.dsn) as conn:
            conn.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema))
            )

    def submit(self):
        response = self.api.post(self.tasks, json=self.request)
        self.assertEqual(response.status_code, 200)
        return response.json["task_id"]

    def assert_job_totals(self, submitted, succeeded, failed):
        lines = self.api.get("/metrics").get_data(as_text=True).splitlines()
        self.assertIn(f"phanmovie_jobs_submitted_total {submitted}", lines)
        self.assertIn(f'phanmovie_jobs_finished_total{{status="succeeded"}} {succeeded}', lines)
        self.assertIn(f'phanmovie_jobs_finished_total{{status="failed"}} {failed}', lines)

    def prepare(self):
        from phanmovie_service.prepare import prepare

        prepare(
            self.store, self.store.claim(["prepare"]), self.cfg, discover_workflows()
        )

    def prepare_with_rewrite(self):
        """Run real preparation with a local rewrite for GPU and storage tests."""
        with patch("phanmovie_service.preprocess.run_for_job", return_value=("A cat outdoors.", {})):
            self.prepare()

    def expire(self, task):
        with self.store.db() as conn:
            conn.execute(
                "UPDATE pm_jobs SET lease=now()-interval '1 second' WHERE id=%s",
                (task,),
            )

    def test_executor_pool_keeps_one_idle_connection(self):
        from app.cluster.store import Store

        with patch.dict(os.environ, PHANMOVIE_DB_POOL_MAX_IDLE_SECONDS="1",
                        PHANMOVIE_DB_POOL_MAX_SIZE='{"executor":2}'):
            store = Store(self.cfg, role="executor")
        pool = store.pool
        self.addCleanup(pool.close)
        pool.wait(timeout=5)
        self.assertEqual(pool.get_stats()["pool_available"], 1)
        with store.db(), store.db():
            self.assertEqual(pool.get_stats()["pool_size"], 2)
        deadline = time.monotonic() + 5
        while pool.get_stats()["pool_size"] > 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(pool.get_stats()["pool_available"], 1)
        with store.db() as conn:
            self.assertEqual(conn.execute("SELECT 1 AS ok").fetchone()["ok"], 1)
        self.assertEqual(pool.get_stats()["connections_num"], 2)

    def test_status_get_reconnects_after_api_pool_shrinks_to_zero(self):
        from phanmovie_service.service import api

        task = self.submit()
        with patch.dict(os.environ, PHANMOVIE_DB_POOL_MAX_IDLE_SECONDS="1",
                        PHANMOVIE_DB_POOL_MAX_SIZE='{"api":1}'), patch(
            "phanmovie_service.service.get_settings", return_value=self.cfg
        ):
            app = api()
        pool = app.extensions["job_store"].pool
        self.addCleanup(pool.close)
        client = app.test_client()
        path = f"{self.tasks}/{task}"
        self.assertEqual(client.get(path).json["id"], task)
        self.assertEqual(pool.max_size, 1)
        deadline = time.monotonic() + 5
        while pool.get_stats()["pool_size"] and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(pool.get_stats()["pool_size"], 0)
        self.assertEqual(client.get(path).json["id"], task)
        self.assertEqual(pool.get_stats()["pool_size"], 1)

    def test_new_task_expires_24_hours_after_creation_by_default(self):
        task_id = self.submit()
        job = self.store.get(task_id)
        self.assertEqual(job.expires_at - job.requested_at, 24 * 3600)
        with self.store.db() as conn:
            row = conn.execute(
                "SELECT expires, created FROM pm_jobs WHERE id=%s", (task_id,)
            ).fetchone()
        self.assertEqual(row["expires"], job.expires_at)
        self.assertEqual(row["created"], job.requested_at)

    def test_workflow_pool_isolates_leases_but_shares_task_reads(self):
        from app.cluster.store import Store
        from phanmovie_service.web import create_app

        settings = replace(self.cfg, execution_mode="dual_gpu_shared_dev", gpu_ids="0,1")

        def replica(name, **overrides):
            cfg = replace(settings, pool=name, **overrides)
            store = Store(cfg)
            self.addCleanup(store.pool.close)
            app = create_app(cfg, job_store=store)
            app.extensions["durable_queue"] = True
            return store, app.test_client()

        source, api = replica("ti2vid_two_stages")
        peer, _ = replica("ti2vid_two_stages", model_root="/new-release/models")
        other, reader = replica("msr_two_stages")
        task = api.post(self.tasks, json=self.request).json["task_id"]
        self.assertEqual(reader.get(self.tasks + "/" + task).status_code, 200)
        self.assertEqual(reader.post(self.tasks, json=self.request).status_code, 503)
        self.assertIsNone(other.claim(["prepare"]))
        row = source.claim(["prepare"])
        source.update(row, release=True, phase="ready")
        self.assertIsNone(other.claim(["ready"]))
        row = peer.claim(["ready"])
        peer.update(row, phase="execute")
        with source.db() as db:
            db.execute("UPDATE pm_jobs SET lease=now() WHERE id=%s", (task,))
        self.assertIsNone(other.claim(["execute"]))
        self.assertEqual(source.claim(["execute"])["id"], task)

    def test_one_router_dispatches_mixed_requests_to_four_pool_apis(self):
        import httpx

        from app.cluster.store import Store
        from phanmovie_router.protocol import REFERENCE_WORKFLOWS, WORKFLOWS
        from phanmovie_router.server import create_app as create_router
        from phanmovie_service.web import create_app

        origins, stores = {}, {}
        for name in sorted(WORKFLOWS):
            cfg = replace(self.cfg, pool=name, execution_mode="dual_gpu_shared_dev", gpu_ids="0,1")
            stores[name] = Store(cfg)
            self.addCleanup(stores[name].pool.close)
            backend = create_app(cfg, job_store=stores[name])
            backend.extensions["durable_queue"] = True
            server = make_server("127.0.0.1", 0, backend, threaded=True)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            origins[name] = [f"http://127.0.0.1:{server.server_port}"]

        with httpx.Client(trust_env=False) as upstream:
            router = create_router(origins, settings=self.cfg, client=upstream).test_client()
            tasks = {}
            for name in stores:
                body = dict(self.request, content=list(self.request["content"]))
                if name in REFERENCE_WORKFLOWS:
                    body["content"].append({"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}})
                if name not in ("ti2vid_two_stages", self.cfg.reference_workflow):
                    body["workflow"] = name
                response = router.post(self.tasks, json=body)
                self.assertEqual(response.status_code, 200, response.data)
                tasks[name] = response.json["id"]

            for name, store in stores.items():
                self.assertEqual(store.claim(["prepare"])["id"], tasks[name])
                self.assertIsNone(store.claim(["prepare"]))
                self.assertEqual(router.get(self.tasks + "/" + tasks[name]).json["metadata"]["workflow"], name)

    def test_disabled_archive_does_not_copy_inputs_on_create_or_purge(self):
        from app.cluster.request_archive import archive_dir
        self.store.archive_requests = False
        self.cfg = replace(self.cfg, archive_requests=False)
        task = self.submit()
        self.assertFalse(archive_dir(self.store.get(task)).exists())
        with patch("phanmovie_service.prepare.save_rewrite") as save:
            self.prepare_with_rewrite()
        save.assert_not_called()
        job = self.store.get(task)
        self.assertEqual(job.status, "queued")
        self.assertFalse(archive_dir(job).exists())
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET expires=0 WHERE id=%s", (task,))
        self.store.clean()
        self.assertIsNone(self.store.get(task))
        self.assertFalse(archive_dir(job).exists())

    def test_preprocess_reclaim_and_fenced_publication(self):
        from app.cluster.store import LostLease
        from app.cluster.request_archive import archive_dir
        from phanmovie_service.prepare import prepare

        self.request["parameters"]["preprocess_prompt"] = True
        task = self.submit()
        stale = self.store.claim(["prepare"])
        self.store.update(stale, enhancer_token=stale["token"])
        self.assertIsNone(self.store.claim(["prepare"]))
        self.expire(task)
        self.assertEqual(self.api.get(f"{self.tasks}/{task}").json["metadata"]["stage"], "processing_queued")
        with patch("phanmovie_service.preprocess.run_for_job", return_value=("accepted rewrite", {})):
            self.prepare()
        job = self.store.get(task)
        archive = archive_dir(job)
        with patch("phanmovie_service.preprocess.run_for_job", return_value=("stale rewrite", {})):
            with self.assertRaises(LostLease):
                prepare(self.store, stale, self.cfg, discover_workflows())
        self.assertEqual(json.loads((archive / "rewrite.json").read_text())["enhanced_prompt"], "accepted rewrite")
        self.assertEqual(self.store.get(task).parameters["seed"], 7)
        second = self.submit()
        self.assertEqual(self.api.get("/queue").json["queue_pending"], [second, task])
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET expires=0 WHERE id=%s", (task,))
        self.store.clean()
        self.assertIsNone(self.store.get(task))
        self.assertFalse((self.store.root / "_scratch" / task).exists())
        self.assertEqual(json.loads((archive / "request.json").read_text())["text"], ["A cat."])
        self.assertEqual(json.loads((archive / "rewrite.json").read_text())["enhanced_prompt"], "accepted rewrite")

    def test_stalled_rewrite_archive_releases_job_and_pool_counter(self):
        from app.cluster import request_archive

        self.request["parameters"]["preprocess_prompt"] = True
        first, second = self.submit(), self.submit()
        entered, release = threading.Event(), threading.Event()
        write = request_archive._write_json

        def stall(path, value):
            if path.parent.name == first and path.name == "rewrite.json":
                entered.set()
                release.wait(10)
            write(path, value)

        with ThreadPoolExecutor(1) as workers, patch.object(request_archive, "_write_json", stall), patch(
            "phanmovie_service.preprocess.run_for_job", return_value=("enhanced", {})
        ):
            pending = workers.submit(self.prepare)
            try:
                self.assertTrue(entered.wait(5))
                with self.store.db() as conn:
                    row = conn.execute("SELECT phase, token FROM pm_jobs WHERE id=%s FOR UPDATE NOWAIT",
                                       (first,)).fetchone()
                    self.assertEqual(row, {"phase": "ready", "token": None})
                    self.assertEqual(conn.execute(
                        "SELECT total FROM pm_prompt_rewrite_totals FOR UPDATE NOWAIT"
                    ).fetchone()["total"], 1)
                self.prepare()
                self.assertFalse(pending.done())
                self.assertEqual(self.store.get(second).parameters["prompt"], "enhanced")
                with self.store.db() as conn:
                    self.assertEqual(conn.execute(
                        "SELECT total FROM pm_prompt_rewrite_totals"
                    ).fetchone()["total"], 2)
            finally:
                release.set()
            pending.result(timeout=5)

    def test_archive_failure_retries_only_the_file_then_cleanup_repairs_it(self):
        from app.cluster.request_archive import archive_dir

        self.request["parameters"]["preprocess_prompt"] = True
        task = self.submit()
        archive = archive_dir(self.store.get(task)) / "rewrite.json"
        with patch("phanmovie_service.preprocess.run_for_job", return_value=("committed", {})) as rewrite, patch(
            "phanmovie_service.prepare.save_rewrite", side_effect=OSError("volume unavailable")
        ) as save, self.assertLogs(level="ERROR") as logs:
            self.prepare()
        self.assertIn(task, logs.output[-1])
        self.assertEqual(save.call_count, 2)
        rewrite.assert_called_once()
        self.assertIsNone(json.loads(archive.read_text())["enhanced_prompt"])
        self.assertEqual(self.store.get(task).parameters["prompt"], "committed")
        with self.store.db() as conn:
            self.assertEqual(conn.execute("SELECT phase FROM pm_jobs").fetchone()["phase"], "ready")
            conn.execute("UPDATE pm_jobs SET expires=0")
        self.assertEqual(self.store.clean(), 1)
        self.assertEqual(json.loads(archive.read_text())["enhanced_prompt"], "committed")

    def test_poll_preparation_stages_and_output_frame_rate(self):
        self.request.update(workflow="dfr_high_quality", fps=30,
                            parameters={"preprocess_prompt": True, "temporal_upscalings": 1})
        task = self.submit()
        observed = []

        def poll():
            result = self.api.get(f"{self.tasks}/{task}").json
            observed.append((result["status"], result["metadata"]["stage"], result["framespersecond"]))

        def rewrite(*args, request_scope, **kwargs):
            poll()
            with request_scope():
                poll()
            return "rewritten", {}

        poll()
        # Simulate the compact body written at acceptance by a pre-upgrade API.
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET body = body #- '{parameters,temporal_upscalings}' WHERE id=%s",
                         (task,))
        poll()
        with patch("phanmovie_service.preprocess.run_for_job", side_effect=rewrite), patch(
            "phanmovie_service.prepare.freeze_inputs", side_effect=lambda job: poll()
        ):
            self.prepare()
        poll()
        expected = ["processing_queued", "processing_queued", "processing_queued",
                    "preprocessing", "processing_queued", "queued"]
        self.assertEqual(observed, [("queued", stage, 60) for stage in expected])

    def test_stage_reporting_error_preserves_prompt_rewrite(self):
        self.request["parameters"]["preprocess_prompt"] = True
        task = self.submit()
        update = self.store.update

        def fail_stage_update(row, **changes):
            if "enhancer_token" in changes:
                raise psycopg.OperationalError("stage update unavailable")
            return update(row, **changes)

        def rewrite(*args, request_scope, **kwargs):
            with request_scope():
                return "rewritten", {}

        with patch.object(self.store, "update", side_effect=fail_stage_update), patch(
            "phanmovie_service.preprocess.run_for_job", side_effect=rewrite
        ):
            self.prepare()
        self.assertEqual(self.store.get(task).parameters["prompt"], "rewritten")
        self.assertEqual(self.api.get(f"{self.tasks}/{task}").json["metadata"]["stage"], "queued")

    def test_running_gpu_survives_new_scheduler_and_returns_download(self):
        from phanmovie_service.scheduler import Scheduler

        launched = threading.Event()
        release = threading.Event()

        def generate(gpu, msg):
            launched.set()
            if not release.wait(4):
                raise RuntimeError("test timeout")
            path = Path(msg.output_dir) / (msg.job_id + ".mp4")
            path.write_bytes(b"test result")
            return {"video_path": str(path), "metadata": {}}

        engine = self.ex.extensions["engine"]
        with patch.object(
            engine.runner, "_execute_job_on_gpu", side_effect=generate
        ) as work:
            task = self.submit()
            self.prepare_with_rewrite()
            stop = threading.Event()
            worker = threading.Thread(target=self.scheduler.tick, args=(stop,))
            worker.start()
            self.assertTrue(launched.wait(3))
            stop.set()
            worker.join(3)
            self.assertFalse(worker.is_alive())
            self.expire(task)
            # The new pod advertises a different executor. This attempt still belongs to the old pod.
            with patch.dict(os.environ, PHANMOVIE_EXECUTOR_URL="", POD_IP="127.0.0.2"):
                replacement = Scheduler(self.store)
            try:
                with self.store.db() as conn:
                    attempt = conn.execute("SELECT attempt FROM pm_jobs WHERE id=%s", (task,)).fetchone()["attempt"]
                release.set()
                with patch.object(replacement.client, "get", wraps=replacement.client.get) as get:
                    self.assertTrue(replacement.tick(threading.Event()))
                get.assert_any_call(f"{self.scheduler.backend}/jobs/{task}/{attempt}")
            finally:
                replacement.client.close()
            self.assertEqual(work.call_count, 1)
        result = self.api.get(self.tasks + "/" + task).json
        self.assertEqual(result["status"], "succeeded")
        with self.api.get(result["url"]) as resp:
            self.assertEqual(resp.data, b"test result")

    def test_takeover_recovers_missing_execution_even_if_put_response_was_lost(self):
        for accepted in (True, False):
            task = self.submit()
            self.prepare_with_rewrite()
            row = self.store.claim(["ready"])
            self.store.update(
                row,
                phase="execute",
                attempt=uuid4(),
                backend=self.scheduler.backend,
                submissions=1,
                accepted=accepted,
            )
            self.expire(task)
            # A new executor at the recorded address can be running the same task under a different attempt.
            engine = self.ex.extensions["engine"]
            with patch.object(engine, "active", (task, str(uuid4()))):
                reply = self.scheduler.client.get(f"{row['backend']}/jobs/{task}/{row['attempt']}")
                self.assertEqual(reply.status_code, 404)
                self.scheduler.tick(threading.Event())
            replacement = self.store.claim(["ready"])
            self.assertEqual(replacement["id"], task)
            self.assertEqual(replacement["submissions"], 1)
            self.store.update(replacement, release=True, phase="done")

    def test_exhausted_missing_execution_has_a_distinct_code(self):
        task = self.submit()
        self.prepare_with_rewrite()
        row = self.store.claim(["ready"])
        self.store.update(row, phase="execute", attempt=uuid4(), backend=self.scheduler.backend,
                          submissions=self.scheduler.limit, accepted=True)
        self.expire(task)
        self.assertTrue(self.scheduler.tick(threading.Event()))
        self.assertEqual(self.store.get(task).request_metadata["monitoring"]["code"], "E3005")
        self.assert_job_totals(1, 0, 1)

    def test_signed_url_rejected_before_persistence(self):
        self.request["content"].append({
            "type": "image_url", "role": "first_frame",
            "image_url": {"url": "https://example.invalid/frame.jpg?signature=private-value"},
        })
        response = self.api.post(self.tasks, json=self.request)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Base64", response.json["error"])
        self.assertNotIn("private-value", response.json["error"])
        self.assert_job_totals(0, 0, 0)
        self.assertIsNone(self.store.claim(["prepare"]))
        self.assertFalse(list(Path(self.tmp.name).rglob("request.json")))
        self.assertFalse(list(Path(self.tmp.name).rglob("input.json")))

    def test_valid_base64_with_invalid_image_bytes_fails_during_preparation(self):
        self.assert_job_totals(0, 0, 0)
        self.request["content"].append(
            {"type": "image_url", "role": "first_frame", "image_url": {"url": "bm90IGFuIGltYWdl"}}
        )
        task = self.submit()
        self.prepare()
        result = self.api.get(self.tasks + "/" + task)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["error"]["code"], "server_error")
        self.assertEqual(result.json["progress"], 100)
        self.assertNotIn("url", result.json)
        self.assert_job_totals(1, 0, 1)
        self.store.delete(task)
        lines = self.api.get("/metrics").get_data(as_text=True).splitlines()
        self.assertIn('phanmovie_pool_completed_24h{pool="ti2vid_two_stages",status="failed"} 1', lines)
        self.assertIn('phanmovie_task_errors_total{pool="ti2vid_two_stages",stage="input",model="none",code="E1002"} 1', lines)

    def test_warning_and_errors_follow_committed_outcome_not_attempt_count(self):
        from io import BytesIO
        from urllib3.response import HTTPResponse
        from phanmovie_service.preprocess import _EndpointUnavailable
        from phanmovie_service.service import api

        self.cfg = replace(self.cfg, enhancer_base_url="http://example.invalid", enhancer_model="primary,backup",
                           enhancer_primary_base_url="")
        with patch("phanmovie_service.service.get_settings", return_value=self.cfg):
            replica = api()
        self.addCleanup(replica.extensions["job_store"].pool.close)
        client = replica.test_client()
        pool = 'pool="ti2vid_two_stages"'
        switch = f'phanmovie_enhancer_fallback_total{{{pool},from_model="primary",to_model="backup"'
        nsfw = f'phanmovie_nsfw_rejections_total{{{pool},model="backup",code="W1001"}}'
        self.assertIn(nsfw + " 0", client.get("/metrics").get_data(as_text=True).splitlines())
        for content, status in (("rewrite", 200), ("[NSFW]", 200), ("private response", 413)):
            task = self.submit()
            data = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            with patch("phanmovie_service.preprocess._open_stream", side_effect=[
                _EndpointUnavailable("write timeout", code="E2002"),
                HTTPResponse(status=status, body=BytesIO(data), preload_content=False),
            ]):
                self.prepare()
            if content == "rewrite":
                with patch.object(self.ex.extensions["engine"].runner, "_execute_job_on_gpu", return_value={}):
                    self.assertTrue(self.scheduler.tick(threading.Event()))
                self.assert_job_totals(1, 1, 0)
            else:
                self.assertIsNone(self.store.claim(["ready"]))
                public = self.api.get(self.tasks + "/" + task).json
                self.assertEqual(public["status"], "failed")
                self.assertEqual(public["error"], {"code": "server_error", "message": "输入内容不合法，请修改提示词后重试"})
                self.assertNotIn("monitoring", public["metadata"])
                if content == "[NSFW]":
                    self.assert_job_totals(2, 1, 0)

        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET phase='done' WHERE phase='done'")
        self.store.migrate()
        self.assert_job_totals(3, 1, 1)
        lines = client.get("/metrics").get_data(as_text=True).splitlines()
        self.assertIn("phanmovie_retained_failures 1", lines)
        self.assertIn('phanmovie_jobs_finished_total{status="warning"} 1', lines)
        self.assertIn(nsfw + " 1", lines)
        self.assertIn(f'phanmovie_prompt_enhancer_attempts_total{{{pool},model="backup",result="warning"}} 1', lines)
        self.assertIn(f'phanmovie_prompt_enhancer_attempts_total{{{pool},model="backup",result="failed"}} 1', lines)
        self.assertIn(f'phanmovie_enhancer_attempt_errors_total{{{pool},model="primary",code="E2002"}} 3', lines)
        self.assertIn(f'phanmovie_enhancer_attempt_errors_total{{{pool},model="backup",code="E2004"}} 1', lines)
        self.assertIn(f'phanmovie_task_errors_total{{{pool},stage="enhancer",model="backup",code="E2004"}} 1', lines)
        self.assertEqual(sum(int(s.split()[-1]) for s in lines if s.startswith("phanmovie_task_errors_total{")), 1)
        for result in ("succeeded", "warning", "failed"):
            self.assertIn(f'{switch},result="{result}"}} 1', lines)
            self.assertIn(f'phanmovie_pool_jobs_finished_total{{{pool},status="{result}"}} 1', lines)
        self.assertNotIn("private response", "\n".join(lines))
        with self.store.db() as conn:
            conn.execute("DELETE FROM pm_jobs")
        retained = self.api.get("/metrics").get_data(as_text=True).splitlines()
        self.assertIn(nsfw + " 1", retained)
        self.assertIn(f'phanmovie_pool_completed_24h{{{pool},status="warning"}} 1', retained)
        self.assertIn(f'phanmovie_pool_completed_24h{{{pool},status="failed"}} 1', retained)
        self.assertIn("phanmovie_retained_failures 0", retained)

    def test_issue_migration_keeps_legacy_baseline_and_counts_only_commits(self):
        from app.cluster.monitoring import issue
        from app.cluster.store import LostLease
        from psycopg.types.json import Jsonb

        with self.store.db() as conn:
            conn.execute("DROP TRIGGER pm_terminal_issue ON pm_jobs")
            conn.execute("DROP TABLE pm_task_issue_totals, pm_enhancer_attempt_error_totals, pm_enhancer_fallback_totals")
            conn.execute("ALTER TABLE pm_recent_completions DROP COLUMN monitor_code")
        self.submit()
        row = self.store.claim(["prepare"])
        body = dict(row["body"], status="failed", finished_at=time.time(),
                    error={"code": "server_error", "message": "输入内容不合法，请修改提示词后重试"})
        self.store.update(row, phase="done", release=True, body=body)
        self.store.migrate()
        self.store.migrate()
        self.submit()
        row = self.store.claim(["prepare"])
        body = dict(row["body"], status="failed", finished_at=time.time())
        body["request_metadata"]["monitoring"] = issue("W1001", "test")
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET phase='done', body=%s WHERE id=%s", (Jsonb(body), row["id"]))
            conn.rollback()
        with self.assertRaises(LostLease):
            self.store.update(dict(row, token=uuid4()), phase="done", body=body)
        body["request_metadata"]["monitoring"] = {"code": "unrecognized", "model": "untrusted"}
        self.store.update(row, phase="done", release=True, body=body)
        self.assert_job_totals(2, 0, 2)
        lines = self.api.get("/metrics").get_data(as_text=True).splitlines()
        self.assertIn('phanmovie_jobs_finished_total{status="warning"} 0', lines)
        self.assertIn('phanmovie_task_errors_total{pool="ti2vid_two_stages",stage="unknown",model="none",code="E9999"} 1', lines)
        self.assertNotIn("untrusted", "\n".join(lines))

    def test_shutdown_receipt_keeps_task_running_and_fences_late_results(self):
        from app.cluster.attempts import EXECUTOR_SHUTDOWN, attempt_dir
        from app.cluster.store import LostLease

        task = self.submit()
        self.prepare_with_rewrite()
        initial = self.store.claim(["ready"])
        attempt = uuid4()
        self.store.update(initial, phase="execute", backend=self.scheduler.backend,
                          attempt=attempt, accepted=True, submissions=1)
        directory = attempt_dir(self.store, task, str(attempt))
        directory.mkdir(parents=True)
        receipt = {"status": "failed", "error": {"code": EXECUTOR_SHUTDOWN, "message": "drain expired"},
                   "stage": None, "gpu_index": 0, "progress": 100, "artifacts": {}}
        (directory / "result.json").write_text(json.dumps(receipt))
        self.expire(task)
        self.scheduler.tick(threading.Event())
        response = self.api.get(self.tasks + "/" + task).json
        self.assertEqual(response["status"], "running")
        self.assertLess(response["progress"], 100)
        self.assertNotIn("error", response)
        self.assert_job_totals(1, 0, 0)

        # Even a successful receipt arriving late in the old directory cannot win.
        (directory / "result.json").write_text(json.dumps(dict(receipt, status="completed")))
        with self.assertRaises(LostLease):
            self.store.update(initial, release=True, phase="done")
        def generate(gpu, msg):
            self.assertEqual(msg.parameters["seed"], 7)
            path = Path(msg.output_dir) / (task + ".mp4")
            path.write_bytes(b"replacement")
            return {"video_path": str(path)}
        with patch.object(self.ex.extensions["engine"].runner, "_execute_job_on_gpu", side_effect=generate):
            self.scheduler.tick(threading.Event())
        response = self.api.get(self.tasks + "/" + task).json
        self.assertEqual(response["status"], "succeeded")
        with self.api.get(response["url"]) as video:
            self.assertEqual(video.data, b"replacement")
        self.assert_job_totals(1, 1, 0)
        with self.store.db() as conn:
            row = conn.execute("SELECT attempt,submissions FROM pm_jobs WHERE id=%s", (task,)).fetchone()
        self.assertNotEqual(row["attempt"], attempt)
        self.assertEqual(row["submissions"], 2)

    def test_failed_receipts_preserve_real_errors_and_enforce_submission_budget(self):
        from app.cluster.attempts import EXECUTOR_SHUTDOWN, attempt_dir

        for code, message, count, expected in [
            ("server_error", "execution cancelled", 1, "execution cancelled"),
            ("server_error", "invalid video output", 1, "invalid video output"),
            (EXECUTOR_SHUTDOWN, "executor stopped", 2, "GPU submission limit reached"),
        ]:
            with self.subTest(message=message):
                task = self.submit()
                self.prepare_with_rewrite()
                row = self.store.claim(["ready"])
                attempt = uuid4()
                self.store.update(row, phase="execute", attempt=attempt, accepted=True,
                                  backend="http://127.0.0.1:1", submissions=count)
                directory = attempt_dir(self.store, task, str(attempt))
                directory.mkdir(parents=True)
                (directory / "result.json").write_text(json.dumps({
                    "status": "failed", "error": {"code": code, "message": message},
                    "gpu_index": 0, "stage": None, "progress": 100, "artifacts": {},
                }))
                self.expire(task)
                self.scheduler.tick(threading.Event())
                result = self.api.get(self.tasks + "/" + task).json
                self.assertEqual(result["status"], "failed")
                self.assertIn(expected, result["error"]["message"])
                monitor = self.store.get(task).request_metadata["monitoring"]
                self.assertEqual(monitor["code"], "E3004" if code == EXECUTOR_SHUTDOWN else "E9999")

    def test_import_and_cleanup_preserve_other_upload_references(self):
        from dataclasses import asdict
        from phanmovie_service.main import import_terminal
        from app.jobs import Job, new_job_id

        root = Path(self.tmp.name)
        uploads = root / "_uploads"
        uploads.mkdir()
        asset = uploads / "existing.png"
        asset.write_bytes(b"input")
        ids = []
        for _ in range(2):
            task = new_job_id()
            ids.append(task)
            video = root / (task + ".mp4")
            video.write_bytes(b"video")
            job = Job(
                task,
                "msr_two_stages",
                status="completed",
                parameters={"reference_images": [str(asset)]},
            )
            (root / (task + ".json")).write_text(json.dumps(asdict(job)))
        import_terminal(self.store)
        import_terminal(self.store)
        self.assertEqual(len(self.store.list()[0]), 2)
        self.assert_job_totals(0, 0, 0)
        with self.api.get("/download/output/" + ids[0] + ".mp4") as resp:
            self.assertEqual(resp.data, b"video")
        self.store.delete(ids[0])
        self.assertTrue(asset.exists())
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET expires=0 WHERE id=%s", (ids[1],))
        # Start the normal Service against the isolated schema and shared directory.
        # Retention must run even while this replica has no generation tasks to claim.
        old_access_log = root / "server.log.2000-01-01"
        old_access_log.write_text("expired access log\n")
        root_dir = Path(__file__).resolve().parents[1]
        env = dict(
            os.environ,
            PHANMOVIE_OUTPUT_DIR=str(root),
            PHANMOVIE_PORT="0",
            PHANMOVIE_REAPER_INTERVAL_S="0.1",
            PHANMOVIE_API_WORKERS="1",
            PATH=os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
        )
        with subprocess.Popen(
            [root_dir / "phanmovie_service/entrypoint.sh"], cwd=root_dir, env=env
        ) as service:
            try:
                deadline = time.monotonic() + 10
                while (asset.exists() or old_access_log.exists()) and time.monotonic() < deadline:
                    self.assertIsNone(service.poll(), "Service exited before maintenance ran")
                    time.sleep(0.05)
            finally:
                service.terminate()
        self.assertFalse(asset.exists())
        self.assertFalse(old_access_log.exists())
        self.assertIsNone(self.store.get(ids[1]))

    def test_concurrent_startup_and_legacy_fast_path(self):
        from app.cluster import schema

        # Simulate the pre-versioned queue with an old cleaner holding row locks.
        with self.store.db() as conn:
            conn.execute("DROP TABLE pm_maintenance, pm_schema_version")
        with self.store.db() as old:
            old.execute("SELECT id FROM pm_jobs FOR UPDATE")
            self.store.migrate()  # Any ALTER TABLE would time out here.
        with self.store.db() as blocker:
            blocker.execute("SELECT pg_advisory_xact_lock(65001401)")
            blocker.execute("LOCK TABLE pm_jobs IN ACCESS EXCLUSIVE MODE")
            self.store.migrate()  # No queue access or advisory lock on a current schema.

        with self.store.db() as conn:
            conn.execute("ALTER TABLE pm_jobs DROP COLUMN takeovers")
        barrier = threading.Barrier(22, timeout=10)

        def startup(_):
            barrier.wait()
            schema.migrate(lambda: psycopg.connect(self.store.dsn, row_factory=psycopg.rows.dict_row))

        with patch.object(schema.logger, "info") as installed, ThreadPoolExecutor(22) as pool:
            list(pool.map(startup, range(22)))
        self.assertEqual(installed.call_count, 1)
        with self.store.db() as conn:
            conn.execute("SELECT takeovers FROM pm_jobs LIMIT 0")

    def test_one_scheduled_cleanup_per_interval_across_replicas(self):
        from app.cluster.store import Store
        from app.cluster import cleanup

        with self.store.db() as old:
            old.execute("SELECT pg_advisory_xact_lock(65001402)")
            self.assertEqual(self.store.clean(scheduled=True), 0)
            self.assertEqual(old.execute("SELECT sum(runs) AS n FROM pm_maintenance").fetchone()["n"], 0)

        with patch.dict(os.environ, PHANMOVIE_DB_POOL_MAX_SIZE="22"):
            store = Store(self.cfg, role="prepare")
        self.addCleanup(store.pool.close)
        barrier = threading.Barrier(22, timeout=10)

        def check(_):
            barrier.wait()
            return store.clean(scheduled=True)

        with ThreadPoolExecutor(22) as pool:
            list(pool.map(check, range(22)))
        with self.store.db() as conn:
            rows = conn.execute("SELECT kind,runs FROM pm_maintenance").fetchall()
            self.assertEqual({r["kind"]: r["runs"] for r in rows}, {"jobs": 1, "orphans": 1, "archives": 1})
            conn.execute("UPDATE pm_maintenance SET next_run=now() WHERE kind='jobs'")
        with patch.object(cleanup, "_orphans") as sweep, patch.object(cleanup, "clean_request_archives") as archives:
            self.store.clean(scheduled=True)
            sweep.assert_not_called()
            archives.assert_not_called()
        metrics = self.api.get("/metrics").get_data(as_text=True)
        self.assertIn('phanmovie_cleanup_runs_total{kind="jobs"} 2\n', metrics)
        with patch.object(cleanup.psycopg, "connect") as connect:
            self.store.clean(scheduled=True)
            connect.assert_not_called()

    def test_cleanup_releases_schedule_row_before_opening_dedicated_connection(self):
        from app.cluster import cleanup

        acquire = cleanup._acquire_session

        def check(store, stack):
            with store.db() as conn:
                conn.execute("SELECT 1 FROM pm_maintenance WHERE kind='jobs' FOR UPDATE NOWAIT")
            return acquire(store, stack)

        with patch.object(cleanup, "_acquire_session", side_effect=check) as session:
            self.store.clean(scheduled=True)
        session.assert_called_once()

    def test_cleanup_skips_locked_and_busy_jobs_and_drains_batches(self):
        from app.cluster.cleanup import BATCH

        busy = self.submit()
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET expires=0")
            conn.execute("""
                INSERT INTO pm_jobs(id,recipe,body,created,expires,phase)
                SELECT id, '', jsonb_build_object('id',id,'workflow_name','msr_two_stages'), 0, 0, 'done'
                FROM (SELECT 'vid_' || lpad(to_hex(i),24,'0') AS id FROM generate_series(1,%s) i) t""",
                (BATCH + 1,),
            )
        with self.store.db() as blocker:
            locked = blocker.execute("SELECT id FROM pm_jobs WHERE phase='done' LIMIT 1 FOR UPDATE").fetchone()["id"]
            self.assertEqual(self.store.clean(scheduled=True), BATCH)
            self.assertEqual(blocker.execute(
                "SELECT phase FROM pm_jobs WHERE id=%s", (locked,)
            ).fetchone()["phase"], "done")
        self.assertEqual(self.store.clean(scheduled=True), 1)
        self.assertEqual(self.store.clean(scheduled=True), 0)
        self.assertEqual([job.id for job in self.store.list()[0]], [busy])

    def test_cleanup_timeout_is_bounded_and_reported(self):
        from app.cluster import cleanup

        with self.store.db() as blocker, self.assertLogs(cleanup.logger, "ERROR"):
            blocker.execute("LOCK TABLE pm_jobs IN ACCESS EXCLUSIVE MODE")
            started = time.monotonic()
            self.assertEqual(self.store.clean(scheduled=True), 0)
            self.assertLess(time.monotonic() - started, 3)
        metrics = self.api.get("/metrics").get_data(as_text=True)
        self.assertIn('phanmovie_cleanup_lock_timeouts_total{kind="jobs"} 1\n', metrics)
        self.assertIn('phanmovie_cleanup_failures_total{kind="jobs"} 1\n', metrics)
        with self.store.db() as conn:
            row = conn.execute("SELECT last_success FROM pm_maintenance WHERE kind='jobs'").fetchone()
            self.assertIsNone(row["last_success"])
        # EXTRACT returns a float on PostgreSQL 13, so zero can be printed as 0.0.
        self.assertRegex(
            metrics, r'(?m)^phanmovie_cleanup_last_success_timestamp_seconds\{kind="jobs"\} 0(?:\.0+)?$'
        )

    def test_purge_survives_connection_loss_and_file_errors(self):
        from app.cluster import cleanup
        from app.cluster.request_archive import archive_dir

        first, second = self.submit(), self.submit()
        archive = archive_dir(self.store.get(first))
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET phase='done', expires=0")
        original = cleanup._remove_job_files

        def disconnect(conn, store, row):
            original(conn, store, row)
            conn.close()  # Simulate losing the session just before the final DELETE.

        with patch.object(cleanup, "_remove_job_files", disconnect), self.assertRaises(psycopg.OperationalError):
            self.store.clean(scheduled=True)
        self.assertFalse((self.store.root / "_scratch" / first).exists())
        self.assertTrue((self.store.root / "_scratch" / second).exists())
        with self.store.db() as conn:
            self.assertEqual(conn.execute("SELECT count(*) AS n FROM pm_jobs WHERE phase='purge'").fetchone()["n"], 2)
            self.assertTrue(conn.execute("SELECT pg_try_advisory_xact_lock(65001403) AS ok").fetchone()["ok"])
            self.assertTrue(conn.execute("SELECT pg_try_advisory_xact_lock(65001402) AS ok").fetchone()["ok"])

        def fail_first(conn, store, row):
            if row["id"] == first:
                raise OSError("volume unavailable")
            original(conn, store, row)

        with patch.object(cleanup, "_remove_job_files", fail_first), self.assertLogs(cleanup.logger, "ERROR"):
            self.assertEqual(self.store.clean(scheduled=True), 1)
        self.assertFalse((self.store.root / "_scratch" / second).exists())
        self.assertEqual(self.store.clean(), 1)
        self.assertTrue((archive / "request.json").exists())
        with self.store.db() as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM pm_jobs").fetchone())

    def test_orphans_skip_registered_and_inflight_uploads(self):
        from app.jobs import new_job_id
        from app.cluster import cleanup

        directory = self.store.root / "_uploads"
        directory.mkdir()
        upload = directory / "asset.png"
        upload.write_bytes(b"shared asset")
        os.utime(upload, (0, 0))
        scratch = self.store.root / "_scratch" / new_job_id()
        scratch.mkdir()
        os.utime(scratch, (0, 0))
        with cleanup.job_registration(self.store, [str(upload)]) as submitting:
            with self.store.db() as conn:
                state = conn.execute("SELECT state, xact_start FROM pg_stat_activity WHERE pid=%s",
                                     (submitting.info.backend_pid,)).fetchone()
                self.assertEqual(state, {"state": "idle", "xact_start": None})
            self.store.clean()
            self.assertTrue(upload.exists())
            self.assertFalse(scratch.exists())

        def submit():
            return self.store.create(workflow_name="msr_two_stages", output_root=self.tmp.name,
                                     parameters={"prompt": "x", "image": str(upload)})

        with self.store.db() as cleaner:
            cleaner.execute("SELECT pg_advisory_xact_lock_shared(65001402)")
            job = submit()
        self.store.clean()
        self.assertTrue(upload.is_file())
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET phase='purge' WHERE id=%s", (job.id,))
        self.store.clean(job.id)
        self.assertFalse(upload.exists())
        with self.assertRaisesRegex(ValueError, "no longer exists"):
            submit()

    def test_upload_unlink_excludes_registration_only_for_the_unlink(self):
        from app.cluster import cleanup

        directory = self.store.root / "_uploads"
        directory.mkdir()
        asset = directory / "unreferenced.png"
        asset.write_bytes(b"test")
        os.utime(asset, (0, 0))
        entered, release = threading.Event(), threading.Event()
        unlink = Path.unlink

        def stalled(path, *args, **kwargs):
            if path == asset:
                entered.set()
                release.wait(10)
            return unlink(path, *args, **kwargs)

        def register():
            with cleanup.job_registration(self.store, [str(asset)]):
                pass

        with ThreadPoolExecutor(2) as pool, patch.object(Path, "unlink", stalled):
            cleaning = pool.submit(self.store.clean, scheduled=True)
            try:
                self.assertTrue(entered.wait(5))
                with self.store.db() as conn:
                    conn.execute("LOCK TABLE pm_jobs IN ACCESS EXCLUSIVE MODE NOWAIT")
                    self.assertFalse(conn.execute(
                        "SELECT pg_try_advisory_xact_lock_shared(65001402) AS ok"
                    ).fetchone()["ok"])
                waiting = pool.submit(register)
                live = self.submit()
                self.assertEqual(self.api.get(f"{self.tasks}/{live}").status_code, 200)
                self.assertFalse(waiting.done())
            finally:
                release.set()
            cleaning.result(timeout=5)
            with self.assertRaisesRegex(ValueError, "no longer exists"):
                waiting.result(timeout=5)
        with self.store.db() as conn:
            self.assertTrue(conn.execute(
                "SELECT pg_try_advisory_xact_lock(65001402) AS ok"
            ).fetchone()["ok"])

    def test_role_timeouts_and_retryable_api_errors(self):
        from app.cluster.store import Store

        for role, expected in (
            ("executor", ("2s", "5s")), ("prepare", ("3s", "10s")),
            ("schedule", ("3s", "10s")), ("api", ("5s", "15s")),
        ):
            store = Store(self.cfg, role=role)
            self.addCleanup(store.pool.close)
            with store.db() as conn:
                self.assertEqual(conn.execute("SHOW lock_timeout").fetchone()["lock_timeout"], expected[0])
                self.assertEqual(conn.execute("SHOW statement_timeout").fetchone()["statement_timeout"], expected[1])
        task = self.submit()
        with self.store.db() as blocker:
            blocker.execute("LOCK TABLE pm_jobs IN ACCESS EXCLUSIVE MODE")
            with ThreadPoolExecutor(3) as pool:
                get = pool.submit(self.api.get, self.tasks + "/" + task)
                post = pool.submit(self.api.application.test_client().post, self.tasks, json=self.request)
                ready = pool.submit(self.api.application.test_client().get, "/readyz")
                self.assertEqual(ready.result(timeout=3).status_code, 503)
                for result in (get, post):
                    response = result.result(timeout=6)
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json["error"]["code"], "database_timeout")
        self.assertEqual(self.api.get("/readyz").status_code, 200)
        self.assertEqual(len(self.store.list()[0]), 1)
        with self.store.db() as conn:
            self.assertEqual(conn.execute("SHOW lock_timeout").fetchone()["lock_timeout"], "5s")

    def test_slow_cleanup_has_no_transaction_and_allows_traffic(self):
        from phanmovie_service.service import api

        task = self.submit()
        self.prepare_with_rewrite()
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET expires=0 WHERE id=%s", (task,))
        scratch = self.store.root / "_scratch" / task
        entered, release = threading.Event(), threading.Event()
        delay = float(os.getenv("PHANMOVIE_TEST_STALL_SECONDS", "0"))
        real_remove = shutil.rmtree

        def slow_remove(path, *args, **kwargs):
            if path == scratch:
                entered.set()
                release.wait(delay + 20)
            return real_remove(path, *args, **kwargs)

        with ThreadPoolExecutor(1) as executor, patch("shutil.rmtree", slow_remove):
            cleanup = executor.submit(self.store.clean, scheduled=True)
            try:
                self.assertTrue(entered.wait(5))
                started = time.monotonic()
                with self.store.db() as conn:
                    conn.execute("LOCK TABLE pm_jobs IN ACCESS EXCLUSIVE MODE NOWAIT")
                    self.assertEqual(conn.execute(
                        "SELECT phase FROM pm_jobs WHERE id=%s", (task,)
                    ).fetchone()["phase"], "purge")
                    self.assertFalse(conn.execute(
                        "SELECT pg_try_advisory_xact_lock(65001402) AS ok"
                    ).fetchone()["ok"])
                    state = conn.execute("""
                        SELECT state, xact_start FROM pg_stat_activity a JOIN pg_locks l USING(pid)
                        WHERE a.application_name='phanmovie-cleanup' AND l.locktype='advisory'
                        AND l.objid=65001403 AND l.granted""").fetchone()
                    self.assertEqual(state, {"state": "idle", "xact_start": None})
                self.assertEqual(self.store.clean(scheduled=True), 0)
                with patch("phanmovie_service.service.get_settings", return_value=self.cfg):
                    replica = api()
                self.addCleanup(replica.extensions["job_store"].pool.close)
                other = replica.test_client()
                while True:
                    before = time.monotonic()
                    live = self.submit()
                    self.assertEqual(other.get(f"{self.tasks}/{live}").status_code, 200)
                    self.assertEqual(other.get("/readyz").status_code, 200)
                    self.assertLess(time.monotonic() - before, 2)
                    remaining = delay - (time.monotonic() - started)
                    if remaining <= 0:
                        break
                    time.sleep(min(10, remaining))
                self.assertFalse(cleanup.done())
            finally:
                release.set()
            self.assertEqual(cleanup.result(timeout=5), 1)
        self.assertFalse(scratch.exists())

    def test_monitoring_and_idempotent_schema(self):
        from phanmovie_service.service import api

        self.submit()
        # Simulate the schema used before takeover counters were introduced.
        with self.store.db() as conn:
            conn.execute("ALTER TABLE pm_jobs DROP COLUMN takeovers")
        with patch("phanmovie_service.service.get_settings", return_value=self.cfg):
            app = api()
        self.addCleanup(app.extensions["job_store"].pool.close)
        client = app.test_client()
        self.assertEqual(client.get("/readyz").status_code, 200)
        metrics = client.get("/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertIn(b'phanmovie_jobs{phase="prepare"} 1', metrics.data)
        self.assertIn(b"phanmovie_retained_takeovers 0", metrics.data)
        self.assertIn(b"phanmovie_jobs_submitted_total 1\n", metrics.data)
        self.assertEqual(self.ex.test_client().get("/ready").status_code, 403)

    def test_gpu_metrics_age_out_retired_pod_addresses(self):
        with self.store.db() as conn:
            for address, age in [("192.0.2.1", 301), ("192.0.2.2", 40), ("192.0.2.3", 0)]:
                conn.execute(
                    """INSERT INTO pm_nodes(backend, recipe, seen, detail)
                       VALUES (%s, %s, now() - %s * interval '1 second',
                               '{"free":true,"ready":true,"gpus":[0,1]}')""",
                    (f"http://{address}:8100", "retired-revision", age),
                )
        metrics = self.api.get("/metrics").get_data(as_text=True).splitlines()
        self.assertIn('phanmovie_gpus{state="dead"} 2', metrics)
        self.assertIn('phanmovie_gpus{state="idle"} 2', metrics)

    def test_prompt_rewrite_counter_counts_only_committed_outcomes(self):
        from phanmovie_service.preprocess import PreprocessError

        def assert_counts(rewritten, fallback):
            lines = self.api.get("/metrics").get_data(as_text=True).splitlines()
            self.assertIn("# TYPE phanmovie_prompt_rewrites_total counter", lines)
            for pool, expected in [
                ("ti2vid_two_stages", (rewritten, fallback)),
                ("msr_two_stages", (0, 0)),
            ]:
                for result, count in zip(("rewritten", "fallback"), expected):
                    self.assertIn(f'phanmovie_prompt_rewrites_total{{pool="{pool}",result="{result}"}} {count}', lines)

        task = self.submit()
        assert_counts(0, 0)
        with patch("phanmovie_service.preprocess.run_for_job", side_effect=PreprocessError("unavailable")):
            self.prepare()
        self.assertEqual(self.store.get(task).status, "failed")
        self.assertIsNone(self.store.claim(["ready"]))
        assert_counts(0, 0)

        self.submit()
        with patch("phanmovie_service.preprocess.run_for_job", return_value=("rewritten prompt", {})):
            # A later preparation failure still commits the completed rewrite.
            with patch("phanmovie_service.prepare.freeze_inputs", side_effect=ValueError("invalid input")):
                self.prepare()
        assert_counts(1, 0)
        self.store.migrate()
        with self.store.db() as conn:
            conn.execute("UPDATE pm_jobs SET expires=0")
        self.store.clean()
        assert_counts(1, 0)

    def test_model_attempts_and_required_rewrite_outcomes_are_counted_separately(self):
        from flask import Flask, request
        from phanmovie_service.service import api

        chat = Flask(__name__)
        remote_model, local_model = 'example-remote', 'example-local'
        responses = {'direct': 200, 'gateway': 200}
        calls = []

        @chat.post('/<route>/chat/completions')
        def rewrite(route):
            calls.append((route, request.json['model']))
            return {'choices': [{'message': {'content': 'new prompt'}}]}, responses[route]

        http = make_server('127.0.0.1', 0, chat, threaded=True)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        base = f'http://127.0.0.1:{http.server_port}'
        self.cfg = replace(self.cfg, enhancer_primary_base_url=base + '/direct', enhancer_primary_model=local_model,
                           enhancer_base_url=base + '/gateway', enhancer_model=remote_model)
        with patch('phanmovie_service.service.get_settings', return_value=self.cfg):
            replica = api()
        self.addCleanup(replica.extensions['job_store'].pool.close)
        metrics_client = replica.test_client()

        def counts():
            lines = metrics_client.get('/metrics').get_data(as_text=True).splitlines()
            return {line.rsplit(' ', 1)[0]: int(line.rsplit(' ', 1)[1]) for line in lines
                    if line.startswith(('phanmovie_prompt_enhancer_attempts_total{', 'phanmovie_prompt_rewrites_total{'))}

        pool = 'pool="ti2vid_two_stages"'
        original = f'phanmovie_prompt_rewrites_total{{{pool},result="fallback"}}'
        rewritten = f'phanmovie_prompt_rewrites_total{{{pool},result="rewritten"}}'

        def attempt(model, result):
            return f'phanmovie_prompt_enhancer_attempts_total{{{pool},model="{model}",result="{result}"}}'

        before = counts()
        self.assertEqual(before[attempt(local_model, 'failed')], 0)
        self.assertEqual(before[attempt(remote_model, 'succeeded')], 0)
        # Even a queued request with preprocess_prompt=False must be rewritten.
        task = self.submit()
        self.prepare()
        self.assertEqual(calls, [('gateway', remote_model)])
        self.assertTrue(self.store.get(task).parameters['preprocess_prompt'])
        self.assertEqual(self.store.get(task).request_metadata['prompt_preprocess']['model'], remote_model)
        first = counts()
        self.assertEqual((first[rewritten], first[original]), (1, 0))
        self.assertEqual(first[attempt(remote_model, 'succeeded')], 1)
        self.assertEqual(first[attempt(local_model, 'succeeded')], 0)

        responses['gateway'] = 429
        task = self.submit()
        self.prepare()
        self.assertEqual(calls[1:], [('gateway', remote_model), ('direct', local_model)])
        self.assertEqual(self.store.get(task).request_metadata['prompt_preprocess']['model'], local_model)
        recovered = counts()
        self.assertEqual((recovered[rewritten], recovered[original]), (2, 0))
        self.assertEqual((recovered[attempt(remote_model, 'failed')], recovered[attempt(local_model, 'succeeded')]), (1, 1))

        responses['direct'] = 503
        task = self.submit()
        self.prepare()
        job = self.store.get(task)
        self.assertEqual(job.status, 'failed')
        self.assertFalse(job.request_metadata['prompt_preprocess']['enhancement_fallback'])
        failed = counts()
        self.assertEqual(calls[3:], [('gateway', remote_model), ('direct', local_model)])
        self.assertEqual((failed[rewritten], failed[original]), (2, 0))
        self.assertEqual(failed[attempt(local_model, 'failed')], 1)
        self.assertEqual((failed[attempt(remote_model, 'failed')], failed[attempt(remote_model, 'succeeded')]), (2, 1))

        self.cfg = replace(self.cfg, enhancer_primary_base_url='', enhancer_base_url='')
        task = self.submit()
        self.prepare()
        self.assertEqual(self.store.get(task).status, 'failed')
        self.assertEqual(len(calls), 5)
        self.assertEqual(counts(), failed)

    def test_prepare_can_skip_enhancement_for_an_already_queued_task(self):
        self.request["parameters"].update(preprocess_prompt=True, enhance_prompt=True)
        task = self.submit()
        self.cfg = replace(self.cfg, service_disable_prompt_enhancement=True)
        self.prepare()
        self.assertEqual(self.store.claim(["ready"])["id"], task)
        job = self.store.get(task)
        self.assertFalse(job.parameters["preprocess_prompt"])
        self.assertNotIn("enhance_prompt", job.parameters)
        self.assertEqual(job.parameters["prompt"], "A cat.")
        with self.store.db() as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM pm_prompt_rewrite_totals").fetchone())
            self.assertIsNone(conn.execute("SELECT 1 FROM pm_prompt_enhancer_attempt_totals").fetchone())

    def test_scaling_metrics_include_older_revisions_in_the_same_pool(self):
        from phanmovie_service.service import api

        clients = []
        for pool in ("ti2vid_two_stages", "ti2vid_two_stages", "msr_two_stages"):
            with patch(
                "phanmovie_service.service.get_settings",
                return_value=replace(self.cfg, pool=pool),
            ):
                app = api()
            store = app.extensions["job_store"]
            self.addCleanup(store.pool.close)
            clients.append((store, app.test_client()))

        source, _ = clients[0]
        msr, _ = clients[2]
        for store, status in ((source, "completed"), (msr, "failed"), (msr, "failed")):
            store.create(workflow_name=store.workflow_pool, parameters={"prompt": "cat"}, output_root=store.root)
            row = store.claim(["prepare"])
            store.update(row, release=True, phase="done", body=dict(row["body"], status=status, finished_at=time.time()))
        with source.db() as conn:
            for phase in ("ready", "ready", "execute", "done"):
                conn.execute(
                    """INSERT INTO pm_jobs(id,recipe,created,expires,phase,body)
                       VALUES (%s,'retired-revision',0,0,%s,jsonb_build_object('workflow_name',%s::text))""",
                    (uuid4().hex, phase, source.workflow_pool),
                )

        for store, client in clients:
            response = client.get("/metrics")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype_params["version"], "0.0.4")
            lines = response.get_data(as_text=True).splitlines()
            same_pool = store.workflow_pool == source.workflow_pool
            pool = store.workflow_pool
            self.assertIn("# TYPE phanmovie_pool_ready_jobs gauge", lines)
            self.assertIn("# TYPE phanmovie_pool_executing_jobs gauge", lines)
            self.assertIn(
                f'phanmovie_pool_ready_jobs{{pool="{pool}"}} {2 if same_pool else 0}',
                lines,
            )
            self.assertIn(
                f'phanmovie_pool_executing_jobs{{pool="{pool}"}} {1 if same_pool else 0}',
                lines,
            )
            self.assertIn('phanmovie_jobs{phase="ready"} 2', lines)
            submitted, succeeded, failed = (1, 1, 0) if same_pool else (2, 0, 2)
            self.assertIn(f'phanmovie_pool_jobs_submitted_total{{pool="{pool}"}} {submitted}', lines)
            for status, count in (("succeeded", succeeded), ("failed", failed)):
                labels = f'pool="{pool}",status="{status}"'
                self.assertIn(f'phanmovie_pool_jobs_finished_total{{{labels}}} {count}', lines)
                self.assertIn(f'phanmovie_pool_completed_24h{{{labels}}} {count}', lines)
            self.assertEqual(sum(s.startswith("phanmovie_pool_jobs_submitted_total{") for s in lines), 1)
            self.assertIn("phanmovie_jobs_submitted_total 3", lines)

    def test_pool_window_uses_finish_time_and_survives_migration_and_retention(self):
        from psycopg.types.json import Jsonb

        now = time.time()
        pool = "msr_two_stages"
        with self.store.db() as conn:
            # Simulate the previous release with jobs created two days ago.
            conn.execute("DROP TRIGGER pm_pool_job_event ON pm_jobs")
            conn.execute("DROP TABLE pm_pool_job_totals, pm_recent_completions")
            for status, hours in (("failed", 23), ("failed", 25), ("completed", 1)):
                body = {"workflow_name": pool, "status": status, "finished_at": now - hours * 3600}
                conn.execute(
                    """INSERT INTO pm_jobs(id,recipe,created,expires,phase,body)
                       VALUES (%s,'old-recipe',%s,0,'done',%s)""",
                    (uuid4().hex, now - 48 * 3600, Jsonb(body)),
                )
        self.store.migrate()
        self.store.migrate()
        with self.store.db() as conn:
            conn.execute("DELETE FROM pm_jobs")
        labels = f'pool="{pool}",status="failed"'

        def metrics():
            return self.api.get("/metrics").get_data(as_text=True).splitlines()

        lines = metrics()
        self.assertIn(f'phanmovie_pool_completed_24h{{{labels}}} 1', lines)
        self.assertIn(f'phanmovie_pool_completed_24h{{pool="{pool}",status="succeeded"}} 1', lines)
        self.assertIn(f'phanmovie_pool_jobs_finished_total{{{labels}}} 0', lines)
        with self.store.db() as conn:
            conn.execute("UPDATE pm_recent_completions SET finished_at=%s WHERE status='failed'", (now - 25 * 3600,))
        self.assertIn(f'phanmovie_pool_completed_24h{{{labels}}} 0', metrics())
        self.store.clean()
        with self.store.db() as conn:
            remaining = conn.execute("SELECT status FROM pm_recent_completions").fetchall()
            self.assertEqual(remaining, [{"status": "completed"}])

    def test_published_receipt_recovered_after_executor_disappears(self):
        from app.cluster.attempts import attempt_dir

        task = self.submit()
        self.prepare_with_rewrite()
        row = self.store.claim(["ready"])
        attempt = uuid4()
        self.store.update(
            row,
            phase="execute",
            backend="http://127.0.0.1:1",
            attempt=attempt,
            accepted=True,
            submissions=1,
        )
        directory = attempt_dir(self.store, task, str(attempt))
        directory.mkdir(parents=True)
        path = directory / (task + ".mp4")
        path.write_bytes(b"test result")
        (directory / "result.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "artifacts": {"video_path": str(path)},
                    "error": None,
                    "gpu_index": 0,
                    "progress": 100,
                    "stage": None,
                }
            )
        )
        self.expire(task)
        import httpx

        with patch.object(
            self.scheduler, "probe", side_effect=httpx.ConnectError("executor drained")
        ):
            self.scheduler.tick(threading.Event())
        self.assertEqual(self.store.get(task).status, "completed")
        with self.store.db() as conn:
            row = conn.execute(
                "SELECT submissions,takeovers FROM pm_jobs WHERE id=%s", (task,)
            ).fetchone()
        self.assertEqual(row, {"submissions": 1, "takeovers": 1})
        self.assert_job_totals(1, 1, 0)
        self.store.delete(task)
        self.assert_job_totals(1, 1, 0)

    def test_explicit_db_refusal_does_not_launch_gpu(self):
        from psycopg_pool import PoolTimeout

        task = self.submit()
        self.prepare_with_rewrite()
        row = self.store.claim(["ready"])
        attempt = uuid4()
        self.store.update(
            row, phase="execute", backend=self.scheduler.backend, attempt=attempt
        )
        engine = self.ex.extensions["engine"]
        with patch.object(engine.store, "db", side_effect=PoolTimeout("db restarting")) as acquire:
            response = self.scheduler.client.put(
                self.scheduler.backend + f"/jobs/{task}/{attempt}",
                json={"token": str(row["token"])},
            )
        acquire.assert_called_once_with(timeout=4)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["X-Phanmovie-Admission"], "refused")
        self.assertEqual(response.headers["X-Phanmovie-Admission-Code"], "E3001")
        self.assertIsNone(engine.active)

    def test_admission_errors_count_only_when_retries_exhausted(self):
        from psycopg_pool import PoolTimeout

        engine = self.ex.extensions["engine"]
        for exc, code in ((PoolTimeout(), "E3001"), (psycopg.OperationalError(), "E3002"),
                          (psycopg.errors.LockNotAvailable(), "E3003")):
            with self.subTest(code=code):
                task = self.submit()
                self.prepare_with_rewrite()
                with patch.object(engine, "store", SimpleNamespace(root=self.store.root, db=unittest.mock.Mock(side_effect=exc))):
                    self.assertTrue(self.scheduler.tick(threading.Event()))
                    self.assertNotEqual(self.store.get(task).status, "failed")
                    self.assertTrue(self.scheduler.tick(threading.Event()))
                self.assertEqual(self.store.get(task).request_metadata["monitoring"]["code"], code)
                lines = self.api.get("/metrics").get_data(as_text=True).splitlines()
                self.assertIn(f'phanmovie_task_errors_total{{pool="ti2vid_two_stages",stage="database",model="none",code="{code}"}} 1', lines)

    def test_gpu_issue_propagates_without_exposing_internal_code_to_v3(self):
        task = self.submit()
        self.prepare_with_rewrite()
        with patch.object(self.ex.extensions["engine"].runner, "_execute_job_on_gpu",
                          side_effect=RuntimeError("CUDA out of memory")):
            self.assertTrue(self.scheduler.tick(threading.Event()))
        result = self.api.get(self.tasks + "/" + task).json
        self.assertEqual(result["error"]["code"], "gpu_out_of_memory")
        self.assertNotIn("monitoring", result["metadata"])
        lines = self.api.get("/metrics").get_data(as_text=True).splitlines()
        self.assertIn('phanmovie_task_errors_total{pool="ti2vid_two_stages",stage="gpu",model="none",code="E4001"} 1', lines)

    def test_scheduler_requeues_after_executor_pool_timeout(self):
        from app.cluster.store import Store
        from phanmovie_service.scheduler import Scheduler

        task = self.submit()
        self.prepare_with_rewrite()
        engine = self.ex.extensions["engine"]
        # Give the scheduler its usual 5s HTTP timeout instead of the short test lease.
        self.store.seconds = 300
        scheduler = Scheduler(self.store)
        self.addCleanup(scheduler.client.close)
        with patch.dict(os.environ, PHANMOVIE_DB_POOL_MAX_SIZE='{"executor":1}'):
            engine.store = Store(self.cfg, role="executor")
        self.addCleanup(engine.store.pool.close)
        stop = threading.Event()
        with patch.object(engine.runner, "_execute_job_on_gpu", return_value={}) as work:
            with engine.store.db():  # Hold the only connection through admission.
                self.assertTrue(scheduler.tick(stop))
                work.assert_not_called()
            with self.store.db() as conn:
                row = conn.execute(
                    "SELECT phase, accepted, submissions FROM pm_jobs WHERE id=%s", (task,)
                ).fetchone()
            self.assertEqual(row, {"phase": "ready", "accepted": False, "submissions": 1})
            self.assertTrue(scheduler.tick(stop))
            work.assert_called_once()
        self.assertEqual(self.store.get(task).status, "completed")
