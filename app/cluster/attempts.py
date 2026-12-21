"""Private job state and result receipts for a single attempt."""

import json
from uuid import UUID

from app.jobs import JobStore, _JOB_ID_RE

EXECUTOR_SHUTDOWN = "executor_shutdown"


class LocalJobs(JobStore):
    def __init__(self, job):
        super().__init__()
        self._jobs[job.id] = job

    def execution_status(self, task):
        with self._lock:
            job = self._jobs[task]
            result = {
                key: getattr(job, key)
                for key in (
                    "status",
                    "stage",
                    "progress",
                    "error",
                    "artifacts",
                    "gpu_index",
                )
            }
            if job.status == "failed" and "monitoring" in job.request_metadata:
                result["monitor_code"] = job.request_metadata["monitoring"]["code"]
            return result

    def _write_meta(self, job):
        # A private attempt publishes only through the lease-checked store update.
        return False


def attempt_dir(store, task, attempt):
    if not _JOB_ID_RE.fullmatch(task) or str(UUID(attempt)) != attempt:
        raise ValueError("invalid job identifier")
    return store.root / "_scratch" / task / "attempts" / attempt


def saved_result(directory):
    try:
        return json.loads((directory / "result.json").read_text())
    except FileNotFoundError:
        return None
