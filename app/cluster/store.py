"""The public Job document and its private scheduling state share one row."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app.jobs import Job, JobStore, new_job_id
from app.cluster import cleanup, schema
from app.cluster.monitoring import ENHANCER_ERRORS
from app.cluster.request_archive import save_request


class LostLease(Exception):
    pass


_DEFAULT_DB_POOL_SIZES = {"executor": 1, "schedule": 2, "prepare": 2, "api": 4}
_DB_TIMEOUTS = {
    "api": (5, 15),
    "schedule": (3, 10),
    "prepare": (3, 10),
    "executor": (2, 5),
    "maintenance": (1, 10),
    "migrate": (2, 60),
}


def _positive_integer(name: str, value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _db_pool_limits(role: str | None) -> tuple[int, int]:
    size_var = "PHANMOVIE_DB_POOL_MAX_SIZE"
    idle_var = "PHANMOVIE_DB_POOL_MAX_IDLE_SECONDS"
    try:
        sizes = json.loads(os.environ.get(size_var, "{}"))
    except ValueError as exc:
        raise ValueError(f"{size_var} must be a positive integer or a JSON role map") from exc

    if isinstance(sizes, dict):
        for name, value in sizes.items():
            if name not in _DEFAULT_DB_POOL_SIZES:
                raise ValueError(f"{size_var} contains unknown role {name!r}")
            _positive_integer(f"{size_var}.{name}", value)
        # Standalone maintenance, migration and import keep their original limit.
        max_size = sizes.get(role, _DEFAULT_DB_POOL_SIZES.get(role, 8))
    else:
        max_size = _positive_integer(size_var, sizes)

    try:
        max_idle = int(os.environ.get(idle_var, "15"))
    except ValueError as exc:
        raise ValueError(f"{idle_var} must be a positive integer") from exc
    return max_size, _positive_integer(idle_var, max_idle)


class Store:
    def __init__(self, settings, *, role: str | None = None):
        self.root = Path(settings.output_dir).resolve()
        self.archive_requests = settings.archive_requests
        self.retention = settings.retention_hours * 3600
        self.seconds = int(os.environ.get("PHANMOVIE_LEASE_SECONDS", 300))
        if self.seconds < 3:
            raise ValueError("PHANMOVIE_LEASE_SECONDS must be >= 3")
        self.workflow_pool = settings.pool
        self.reaper_interval = settings.reaper_interval_s
        max_size, max_idle = _db_pool_limits(role)
        self.dsn = os.environ["PHANMOVIE_DATABASE_URL"]
        lock, statement = _DB_TIMEOUTS.get(role, (5, 15))

        def configure(conn):
            conn.execute(f"SET lock_timeout='{lock}s'; SET statement_timeout='{statement}s'")
            conn.commit()

        self.pool = ConnectionPool(
            self.dsn,
            open=True,
            check=ConnectionPool.check_connection,
            configure=configure,
            # GPU jobs can outlast max_idle. Keep a connection for the next admission.
            min_size=1 if role == "executor" else 0,
            max_size=max_size,
            max_idle=max_idle,
            kwargs={"row_factory": dict_row, "connect_timeout": 5},
            timeout=8,
        )
        self.db = self.pool.connection

    def migrate(self):
        schema.migrate(self.db)

    def record_enhancer_attempt(self, pool: str, model: str, result: str, *,
                                code: str | None = None, from_model: str | None = None) -> None:
        if result not in ("succeeded", "failed", "warning"):
            raise ValueError("unknown enhancer result")
        with self.db() as conn:
            conn.execute(
                """INSERT INTO pm_prompt_enhancer_attempt_totals (pool, model, result, total)
                   VALUES (%s, %s, %s, 1) ON CONFLICT (pool, model, result)
                   DO UPDATE SET total = pm_prompt_enhancer_attempt_totals.total + 1""",
                (pool, model, result),
            )
            if result == "failed":
                conn.execute(
                    """INSERT INTO pm_enhancer_attempt_error_totals (pool, model, code, total)
                       VALUES (%s, %s, %s, 1) ON CONFLICT (pool, model, code)
                       DO UPDATE SET total = pm_enhancer_attempt_error_totals.total + 1""",
                    (pool, model, code if code in ENHANCER_ERRORS else "E2099"),
                )
            if from_model and from_model != model:
                conn.execute(
                    """INSERT INTO pm_enhancer_fallback_totals (pool, from_model, to_model, result, total)
                       VALUES (%s, %s, %s, %s, 1) ON CONFLICT (pool, from_model, to_model, result)
                       DO UPDATE SET total = pm_enhancer_fallback_totals.total + 1""",
                    (pool, from_model, model, result),
                )

    def create(
        self,
        *,
        workflow_name,
        parameters,
        output_root,
        request_metadata=None,
        raw_parameters=None,
        preparing=True,
        input_request=None,
    ):
        if self.workflow_pool and workflow_name != self.workflow_pool:
            raise ValueError("workflow belongs to another pool")
        job_id = new_job_id()
        directory = self.root / "_scratch" / job_id
        directory.mkdir(parents=True)
        now = time.time()
        metadata = {
            "prompt_preprocess": {
                "original_prompt": parameters["prompt"],
                "enhanced_prompt": "",
                "enhancement_fallback": False,
                "enhancement_error": "",
            },
            **(request_metadata or {}),
        }
        job = Job(
            id=job_id,
            workflow_name=workflow_name,
            output_dir=str(self.root),
            work_dir=str(directory),
            requested_at=now,
            expires_at=now + self.retention,
            parameters=parameters,
            request_metadata=metadata,
            stage="preprocessing" if preparing else None,
        )
        refs = self.upload_refs(job)
        if self.archive_requests and input_request is not None:
            save_request(job, input_request)
        # Large base64 request bodies stay off the polling and scheduling paths.
        with (directory / "input.json").open("x") as f:
            json.dump(raw_parameters if raw_parameters is not None else parameters, f)
            f.flush()
            os.fsync(f.fileno())
        job.parameters = {
            k: parameters[k]
            for k in ("width", "height", "num_frames", "seconds", "fps", "temporal_upscalings")
            if k in parameters
        }
        with cleanup.job_registration(self, refs) as conn:
            conn.execute(
                """INSERT INTO pm_jobs(id,pool,recipe,body,created,expires,phase,refs)
                VALUES(%s,%s,'',%s,%s,%s,'prepare',%s)""",
                (job.id, self.workflow_pool, Jsonb(asdict(job)), now, job.expires_at, refs),
            )
        return job

    def upload_refs(self, job):
        return [
            str(p)
            for p in JobStore._input_paths(job)
            if p.parent == self.root / "_uploads"
        ]

    def get(self, job_id):
        with self.db(timeout=30) as conn:
            row = conn.execute(
                """SELECT body, phase, token=enhancer_token AND lease>now() AS enhancing
                   FROM pm_jobs WHERE id=%s AND phase <> 'purge'""", (job_id,)
            ).fetchone()
        if not row:
            return None
        job = Job(**row["body"])
        if row["phase"] == "prepare":
            job.stage = "preprocessing" if row["enhancing"] else "processing_queued"
        if job.workflow_name == "dfr_high_quality" and "temporal_upscalings" not in job.parameters:
            # Older writers omitted this option from the compact pre-preparation body.
            try:
                raw = (self.root / "_scratch" / job.id / "input.json").read_text()
                job.parameters["temporal_upscalings"] = int(json.loads(raw).get("temporal_upscalings", 0))
            except (OSError, ValueError, TypeError, AttributeError):
                pass  # Imported jobs can lack the original input. Use the workflow default.
        return job

    def list(self, *, limit=20, after=None, status=None):
        where = ["phase <> 'purge'"]
        args = []
        if status:
            where.append("body->>'status'=%s")
            args.append(status)
        if after:
            where.append("""(created,id) < COALESCE((SELECT ROW(created,id) FROM pm_jobs
                         WHERE id=%s AND phase <> 'purge' AND (%s::text IS NULL OR body->>'status'=%s)),
                         ROW('Infinity'::float8,''::text))""")
            args.extend([after, status, status])
        with self.db() as conn:
            rows = conn.execute(
                "SELECT body FROM pm_jobs WHERE "
                + " AND ".join(where)
                + " ORDER BY created DESC,id DESC LIMIT %s",
                (*args, limit + 1),
            ).fetchall()
        return [Job(**r["body"]) for r in rows[:limit]], len(rows) > limit

    def queue(self):
        with self.db() as conn:
            rows = conn.execute("""SELECT id,body->>'status' AS status FROM pm_jobs
                              WHERE phase<>'purge' ORDER BY created DESC,id DESC LIMIT 100000""").fetchall()
        return {
            key: [r["id"] for r in rows if r["status"] == status]
            for key, status in (
                ("queue_running", "in_progress"),
                ("queue_pending", "queued"),
            )
        }

    def delete(self, job_id):
        with self.db() as conn:
            row = conn.execute(
                "SELECT body FROM pm_jobs WHERE id=%s AND phase <> 'purge' FOR UPDATE",
                (job_id,),
            ).fetchone()
            if row:
                if JobStore._busy(Job(**row["body"])):
                    raise ValueError(
                        "cannot delete a task while generation or preprocessing is running"
                    )
                conn.execute(
                    "UPDATE pm_jobs SET phase='purge',token=NULL WHERE id=%s", (job_id,)
                )
        if row:
            self.clean(job_id)

    def prune_uploads(self):
        # The maintenance loop handles cluster-wide retention off the upload path.
        pass

    def clean(self, deleted_id=None, *, scheduled=False):
        return cleanup.run(self, deleted_id, scheduled=scheduled)

    def claim(self, phases):
        with self.db() as conn:
            return conn.execute(
                """WITH chosen AS (
                SELECT id FROM pm_jobs WHERE COALESCE(pool,body->>'workflow_name')=%s AND phase=ANY(%s) AND
                (lease IS NULL OR lease<=now()) ORDER BY (phase='execute') DESC,created,id
                LIMIT 1 FOR UPDATE SKIP LOCKED)
                UPDATE pm_jobs j SET takeovers=takeovers+(token IS NOT NULL)::int, token=%s,lease=now()+%s * interval '1 second'
                FROM chosen WHERE j.id=chosen.id RETURNING j.*""",
                (self.workflow_pool, phases, uuid4(), self.seconds),
            ).fetchone()

    def update(self, row, *, release=False, **changes):
        allowed = {"body", "phase", "attempt", "backend", "accepted", "submissions", "recipe", "enhancer_token"}
        if not changes.keys() <= allowed:
            raise ValueError("unknown scheduling field")
        assignments = [k + "=%s" for k in changes]
        args = [Jsonb(v) if k == "body" else v for k, v in changes.items()]
        if release:
            assignments.extend(["token=NULL", "lease=NULL"])
        else:
            assignments.append("lease=now()+%s * interval '1 second'")
            args.append(self.seconds)
        with self.db() as conn:
            updated = conn.execute(
                "UPDATE pm_jobs SET "
                + ",".join(assignments)
                + " WHERE id=%s AND token=%s AND attempt IS NOT DISTINCT FROM %s"
                  " AND lease>now() AND phase NOT IN ('done','purge')",
                (*args, row["id"], row["token"], row["attempt"]),
            ).rowcount
            if not updated:
                raise LostLease(row["id"])
        row.update(changes)
