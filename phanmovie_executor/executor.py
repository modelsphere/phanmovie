"""One independently addressable GPU group per process."""

import hmac
import json
import logging
import os
import threading
from uuid import UUID

from flask import Flask, abort, jsonify, request
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from app.cluster.attempts import LocalJobs, attempt_dir, saved_result
from app.cluster.monitoring import database_code, gpu_code, issue
from app.config import EXECUTION_GROUP_SIZE
from app.jobs import Job, _JOB_ID_RE
from phanmovie_executor.pool_supervisor import PoolSupervisor
from phanmovie_executor.shared_dev_supervisor import SharedDevSupervisor
from phanmovie_executor.supervisor import Supervisor
from phanmovie_executor.worker.messages import JobMessage


class Executor:
    def __init__(self, settings, store):
        mode = settings.execution_mode
        indices = settings.gpu_indices()
        if len(indices) != EXECUTION_GROUP_SIZE[mode]:
            raise ValueError(f"configure {EXECUTION_GROUP_SIZE[mode]} GPU IDs per executor for {mode}")
        cls = SharedDevSupervisor if mode == "dual_gpu_shared_dev" else Supervisor
        self.runner = (PoolSupervisor if settings.pool else cls)(settings, None)
        self.pool = settings.pool
        self.index = indices[0]
        self.store = store
        self.lock = threading.RLock()
        self.idle = threading.Condition(self.lock)
        self.active = None
        self.local = None
        self.draining = False
        self.cancel = threading.Event()
        self.runner.cancel_event = self.cancel
        self.runner.shutdown_event = threading.Event()

    def health(self):
        with self.lock:
            resident = self.runner.resident_health() if self.pool else {}
            return {
                **resident,
                "pool": self.pool,
                "recipe": "",  # Older schedulers check this key before tracking existing attempts.
                "free": self.active is None,
                "ready": not self.draining and "dead" not in self.runner.worker_states().values(),
                "gpus": self.runner._gpu_ids,
            }

    def status(self, task, attempt):
        directory = attempt_dir(self.store, task, attempt)
        with self.lock:
            if self.active == (task, attempt):
                return self.local.execution_status(task)
            return saved_result(directory)

    def start(self, task, attempt, token, *, refusal_headers=None):
        with self.lock:
            if self.status(task, attempt) is not None:
                return 200
            if not self.health()["ready"] or self.active is not None:
                return 409
            try:
                with self.store.db(timeout=4) as conn:
                    row = conn.execute(
                        """SELECT body FROM pm_jobs WHERE id=%s AND attempt=%s AND
                        token=%s AND COALESCE(pool,body->>'workflow_name')=%s AND phase='execute' AND lease>now()""",
                        (task, attempt, token, self.pool),
                    ).fetchone()
            except (OperationalError, PoolTimeout) as exc:
                # The attempt directory and GPU process have not been created.
                if refusal_headers is not None:
                    refusal_headers["X-Phanmovie-Admission-Code"] = database_code(exc)
                logging.warning("DB admission refused task=%s error=%s sqlstate=%s",
                                task, type(exc).__name__, exc.sqlstate)
                return 503
            if not row or (self.pool and row["body"]["workflow_name"] != self.pool):
                return 412
            directory = attempt_dir(self.store, task, attempt)
            # An unfinished directory means this process previously died after
            # admission. The scheduler must allocate a fresh execution ID.
            try:
                directory.mkdir(parents=True)
            except FileExistsError:
                return 410
            job = Job(**row["body"])
            job.status, job.stage = "queued", None
            job.output_dir = job.work_dir = str(directory)
            self.local = LocalJobs(job)
            self.runner._jobs = self.local
            self.active = (task, attempt)
            self.cancel.clear()
            threading.Thread(
                target=self.run, args=(job, directory), daemon=True
            ).start()
            return 201

    def run(self, job, directory):
        try:
            msg = JobMessage(
                job.id,
                job.workflow_name,
                job.parameters,
                str(directory),
                str(directory),
            )
            self.runner._run_job_on_gpu(self.index, msg)
        except Exception as exc:
            logging.exception("GPU attempt failed for %s", job.id)
            self.local.mark_failed(job.id, str(exc), monitoring=issue(gpu_code(exc)))
        finally:
            with self.lock:
                try:
                    value = self.status(*self.active)
                    tmp = directory / "result.tmp"
                    tmp.write_text(json.dumps(value))
                    tmp.replace(directory / "result.json")
                finally:
                    self.active = None
                    self.local = self.runner._jobs = None
                    self.idle.notify_all()


def create_executor(settings, store):
    token = os.environ["PHANMOVIE_INTERNAL_TOKEN"]
    if not token.strip():
        raise ValueError("empty PHANMOVIE_INTERNAL_TOKEN")
    engine = Executor(settings, store)
    app = Flask("phanmovie-executor")
    app.extensions["engine"] = engine

    @app.before_request
    def authorize():
        if not hmac.compare_digest(
            request.headers.get("Authorization", ""), "Bearer " + token
        ):
            abort(403)

    @app.get("/ready")
    def ready():
        return jsonify(engine.health())

    @app.route("/jobs/<task>/<uuid:attempt>", methods=["GET", "PUT", "DELETE"])
    def execution(task, attempt):
        if not _JOB_ID_RE.fullmatch(task):
            abort(404)
        attempt = str(attempt)
        if request.method == "PUT":
            try:
                lease = UUID(request.get_json()["token"])
            except (TypeError, ValueError, KeyError, AttributeError):
                abort(400)
            headers = {}
            status = engine.start(task, attempt, lease, refusal_headers=headers)
            if status == 503:
                return "", 503, {"X-Phanmovie-Admission": "refused", **headers}
            return "", status
        if request.method == "DELETE":
            with engine.lock:
                if engine.active == (task, attempt):
                    engine.cancel.set()
            return "", 204
        value = engine.status(task, attempt)
        return (jsonify(value), 200) if value else ("", 404)

    return app


def app_factory():
    from app.config import get_settings
    from app.cluster.store import Store

    settings = get_settings()
    store = Store(settings, role="executor")
    import torch

    if max(settings.gpu_indices()) >= torch.cuda.device_count():
        raise RuntimeError("configured GPU IDs are not visible")
    return create_executor(settings, store)
