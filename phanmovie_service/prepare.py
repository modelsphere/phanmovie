"""Re-use the original request preparation against a private attempt document."""

from contextlib import contextmanager
from dataclasses import asdict
import json
import logging
from pathlib import Path
import secrets
import shutil
import threading
import time
from uuid import uuid4

from psycopg import Error as DatabaseError

from phanmovie_service.api.v3 import _process
from phanmovie_service.job_preprocess import preprocess_then_submit
from app.cluster.attempts import LocalJobs
from app.cluster.monitoring import issue, preparation_code
from app.cluster.request_archive import save_rewrite
from app.jobs import Job
from app.media import local_media_path


class Prepared:
    def submit(self, job):
        return job.id


def _archive_rewrite(job):
    """Retry only the file write. Cleanup also restores it from the committed job."""
    start = time.monotonic()
    for attempt in (1, 2):
        try:
            save_rewrite(job)
            break
        except OSError:
            if attempt == 2:
                logging.exception("Rewrite archive deferred until cleanup job=%s", job.id)
                break
            logging.warning("Retrying rewrite archive job=%s", job.id, exc_info=True)
            time.sleep(0.5)
    elapsed = time.monotonic() - start
    if elapsed >= 3:
        logging.warning("Slow rewrite archive job=%s duration_s=%.3f", job.id, elapsed)


def freeze_inputs(job):
    # MSR upstream selects a fresh random seed on each invocation. Other CLIs
    # supply their own deterministic defaults; leave an omitted flag omitted.
    params = job.parameters
    if (
        job.workflow_name in ("msr_two_stages", "dfr_msr")
        and params.get("seed") is None
    ):
        params["seed"] = secrets.randbelow(2**31 - 1)
    directory = Path(job.work_dir)

    def snapshot(source):
        path = Path(local_media_path(source))
        if path.parent == directory:
            return str(path)
        target = directory / (uuid4().hex + path.suffix)
        shutil.copyfile(path, target)
        return str(target)

    for key in ("image", "last_image", "background_image", "audio_ref1", "audio_ref2"):
        if params.get(key):
            params[key] = snapshot(params[key])
    if params.get("reference_images"):
        params["reference_images"] = [snapshot(p) for p in params["reference_images"]]


def prepare(store, row, settings, registry):
    job = Job(**row["body"])
    stop = threading.Event()

    def set_enhancer_token(token):
        try:
            store.update(row, enhancer_token=token)
        except DatabaseError:
            # A transient reporting failure must not discard a successful rewrite.
            logging.exception("could not publish prompt enhancement stage for %s", job.id)

    @contextmanager
    def enhancer_request():
        set_enhancer_token(row["token"])
        try:
            yield
        finally:
            set_enhancer_token(None)

    def renew():
        while not stop.wait(store.seconds / 3):
            try:
                store.update(row)
            except Exception:
                logging.exception("preprocessing lease renewal failed for %s", job.id)
                return

    heartbeat = threading.Thread(target=renew, daemon=True)
    heartbeat.start()
    try:
        draft = LocalJobs(job)
        try:
            root = Path(job.work_dir)
            params = json.loads((root / "input.json").read_text())
            job.work_dir = str(root / str(row["token"]))
            Path(job.work_dir).mkdir()
            workflow = registry[job.workflow_name]
            if "v3" in job.request_metadata:
                _process(job.id, params, workflow, settings, draft, Prepared,
                         record_attempt=store.record_enhancer_attempt, enhancer_request=enhancer_request)
            elif job.stage == "preprocessing":
                preprocess_then_submit(
                    job.id,
                    job.workflow_name,
                    params,
                    settings=settings,
                    job_store=draft,
                    workflow=workflow,
                    supervisor_fn=Prepared,
                    record_attempt=store.record_enhancer_attempt,
                    enhancer_request=enhancer_request,
                )
            else:
                job.parameters = params
            if job.status != "failed":
                freeze_inputs(job)
        except Exception as exc:
            draft.mark_failed(job.id, str(exc), monitoring=issue(preparation_code(exc)))
        phase = "done" if job.status == "failed" else "ready"
        store.update(row, release=True, phase=phase, body=asdict(job))
    finally:
        stop.set()
        heartbeat.join()

    # Only the lease holder that committed the transition can publish the rewrite.
    # Shared storage can stall for minutes. Release both the counter lock and the
    # pool connection before touching it, and don't renew an already released lease.
    if store.archive_requests:
        _archive_rewrite(job)
