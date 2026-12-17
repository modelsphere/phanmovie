"""Role entrypoints for the API, scheduler and queue workers."""

import argparse
from dataclasses import asdict, fields
import json
import logging
import os
import random
import signal
import threading
import time

from psycopg.types.json import Jsonb

from phanmovie_service.prepare import prepare
from phanmovie_service.scheduler import Scheduler
from app.cluster.cleanup import BATCH, lock_upload_refs
from app.cluster.store import LostLease, Store
from app.config import get_settings
from app.jobs import Job, _JOB_ID_RE
from app.workflows import discover_workflows


def import_terminal(store):
    """Import drained legacy results already on the shared mount, idempotently."""
    for path in store.root.glob("vid_*.json"):
        if path.is_symlink() or not _JOB_ID_RE.fullmatch(path.stem):
            continue
        raw = json.loads(path.read_text())
        if raw.get("id") != path.stem or raw.get("status") not in (
            "completed",
            "failed",
        ):
            continue
        job = Job(**{f.name: raw[f.name] for f in fields(Job) if f.name in raw})
        job.expires_at = job.requested_at + store.retention
        if job.expires_at <= time.time():
            continue
        job.output_dir = str(store.root)
        job.work_dir = str(store.root / "_scratch" / job.id)
        job.artifacts = dict(job.artifacts or {})
        job.request_metadata = dict(job.request_metadata or {})
        prompt_file = store.root / "_prompts" / (job.id + ".json")
        if (
            prompt_file.is_file()
            and not prompt_file.is_symlink()
            and not prompt_file.parent.is_symlink()
        ):
            record = json.loads(prompt_file.read_text())
            if isinstance(record, dict):
                audit = job.request_metadata.setdefault("prompt_preprocess", {})
                audit.setdefault(
                    "original_prompt",
                    record.get("prompt", job.parameters.get("prompt", "")),
                )
                for key in (
                    "enhanced_prompt",
                    "enhancement_fallback",
                    "enhancement_error",
                ):
                    if key in record:
                        audit.setdefault(key, record[key])
        if job.status == "completed":
            video = store.root / (job.id + ".mp4")
            if not video.is_file():
                raise FileNotFoundError(video)
            job.artifacts["video_path"] = str(video)
        refs = store.upload_refs(job)
        with store.db() as conn:
            # Legacy terminal results may legitimately lack their inputs.
            lock_upload_refs(conn, refs, allow_missing=True)
            conn.execute(
                """INSERT INTO pm_jobs(id,pool,recipe,created,expires,phase,body,refs)
                VALUES(%s,%s,'',%s,%s,'done',%s,%s) ON CONFLICT(id) DO NOTHING""",
                (
                    job.id,
                    store.workflow_pool,
                    job.requested_at,
                    job.expires_at,
                    Jsonb(asdict(job)),
                    refs,
                ),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "role",
        choices=("migrate", "import-legacy", "prepare", "schedule", "maintenance"),
    )
    role = parser.parse_args().role
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    store = Store(settings, role=role)
    store.migrate()
    if role == "migrate":
        return
    if role == "import-legacy":
        import_terminal(store)
        return
    drain = threading.Event()
    stop = threading.Event()

    def shutdown(*_):
        if not drain.is_set():
            drain.set()
            timer = threading.Timer(
                float(os.getenv("PHANMOVIE_DRAIN_SECONDS", "30")), stop.set
            )
            timer.daemon = True
            timer.start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    registry = discover_workflows()

    scheduler = Scheduler(store) if role == "schedule" else None

    def work(worker_role):
        if scheduler:
            threading.Thread(
                target=scheduler.report_health, args=(stop,), daemon=True
            ).start()
        if worker_role == "maintenance":
            # Stagger the lightweight due check across replicas started together.
            drain.wait(random.uniform(0, min(10, settings.reaper_interval_s / 10)))
        while not drain.is_set():
            try:
                if scheduler and scheduler.tick(stop, drain):
                    continue
                if worker_role == "prepare":
                    row = store.claim(["prepare"])
                    if row:
                        prepare(store, row, settings, registry)
                        continue
                if worker_role == "maintenance":
                    if store.clean(scheduled=True) == BATCH:
                        continue
                    drain.wait(settings.reaper_interval_s)
                    continue
            except LostLease:
                logging.info("lease transferred; discarding local result")
            except Exception:
                logging.exception("%s iteration failed", worker_role)
                if worker_role == "maintenance":
                    drain.wait(min(settings.reaper_interval_s, random.uniform(15, 30)))
                    continue
            drain.wait(1)

    count = int(os.getenv("PHANMOVIE_PREPARE_WORKERS", "2")) if role == "prepare" else 1
    if count < 1:
        raise ValueError("PHANMOVIE_PREPARE_WORKERS must be positive")
    worker_roles = [role] * count
    if role == "prepare":
        worker_roles.append("maintenance")
    workers = [
        threading.Thread(target=work, args=(worker_role,), name=worker_role, daemon=True)
        for worker_role in worker_roles
    ]
    for worker in workers:
        worker.start()
    while any(w.is_alive() for w in workers) and not stop.wait(0.2):
        pass


if __name__ == "__main__":
    main()
