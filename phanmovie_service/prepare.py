"""Re-use the original request preparation against a private attempt document."""

from contextlib import contextmanager
from dataclasses import asdict
import json
import logging
from pathlib import Path
import secrets
import shutil
import threading
from uuid import uuid4

from psycopg import Error as DatabaseError

from phanmovie_service.api.v3 import _process
from phanmovie_service.job_preprocess import preprocess_then_submit
from app.cluster.attempts import LocalJobs
from app.cluster.request_archive import archive_download
from app.jobs import Job
from app.media import materialise_input


class Prepared:
    def submit(self, job):
        return job.id


def freeze_inputs(job, *, archive_requests=False):
    # MSR upstream selects a fresh random seed on each invocation. Other CLIs
    # supply their own deterministic defaults; leave an omitted flag omitted.
    params = job.parameters
    if (
        job.workflow_name in ("msr_two_stages", "dfr_msr")
        and params.get("seed") is None
    ):
        params["seed"] = secrets.randbelow(2**31 - 1)
    directory = Path(job.work_dir)

    def snapshot(source, *, image=False):
        path = Path(materialise_input(source, job.work_dir))
        if archive_requests and image and source.startswith(("http://", "https://")):
            archive_download(job, source, path)
        if path.parent == directory:
            return str(path)
        target = directory / (uuid4().hex + path.suffix)
        shutil.copyfile(path, target)
        return str(target)

    for key in ("image", "last_image", "background_image", "audio_ref1", "audio_ref2"):
        if params.get(key):
            params[key] = snapshot(params[key], image=key in ("image", "last_image", "background_image"))
    if params.get("reference_images"):
        params["reference_images"] = [snapshot(p, image=True) for p in params["reference_images"]]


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
                freeze_inputs(job, archive_requests=settings.archive_requests)
        except Exception as exc:
            draft.mark_failed(job.id, str(exc))
        phase = "done" if job.status == "failed" else "ready"
        store.update(row, release=True, phase=phase, body=asdict(job))
    finally:
        stop.set()
        heartbeat.join()
