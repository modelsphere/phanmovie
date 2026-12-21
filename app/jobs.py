"""Generation task state and persistent local job storage."""


from __future__ import annotations

import json
import logging
import os
import math
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterator

from app.config import DEFAULT_ARCHIVE_REQUESTS, DEFAULT_RETENTION_HOURS
from app.cluster.request_archive import clean_request_archives, preserve_before_expiry, save_request, save_rewrite

logger = logging.getLogger(__name__)

JOB_ID_PREFIX = "vid_"
JOB_ID_BODY_LEN = 24
_JOB_ID_RE = re.compile(r"vid_[0-9a-f]{24}\Z")


def new_job_id() -> str:
    return JOB_ID_PREFIX + uuid.uuid4().hex[:JOB_ID_BODY_LEN]


@dataclass
class Job:
    id: str
    workflow_name: str
    status: str = "queued"           # queued | in_progress | completed | failed
    progress: int = 0                # 0..100
    #: Fine-grained stage within ``status`` (e.g. ``preprocessing`` / ``stage_1`` /
    #: ``stage_2`` / ``decode``). Surfaced to clients under ``metadata.stage``; the
    #: coarse status is tracked separately.
    stage: str | None = None
    requested_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    expires_at: float | None = None  # Unix ts after which outputs may be reaped
    parameters: dict[str, Any] = field(default_factory=dict)
    #: Non-artifact metadata captured at submit time (e.g. the prompt rewrite),
    #: merged into ``metadata`` alongside whatever the worker reports.
    request_metadata: dict[str, Any] = field(default_factory=dict)
    gpu_index: int | None = None
    error: dict[str, str] | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    output_dir: str = ""
    work_dir: str = ""


class JobStore:
    """Thread-safe task index backed by atomic JSON metadata and restart recovery."""

    def __init__(self, retention_hours: int = DEFAULT_RETENTION_HOURS, output_root: str | None = None,
                 *, archive_requests: bool = DEFAULT_ARCHIVE_REQUESTS) -> None:
        self.archive_requests = archive_requests
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._retention_seconds = retention_hours * 3600
        self._roots: set[Path] = set()
        if output_root is not None:
            root = Path(output_root).resolve()
            root.mkdir(parents=True, exist_ok=True)
            self._roots.add(root)
            self._restore(root)
            self.reap_expired()

    # ---------- CRUD ----------

    def create(
        self,
        *,
        workflow_name: str,
        parameters: dict[str, Any],
        output_root: str,
        request_metadata: dict[str, Any] | None = None,
        input_request: dict | None = None,
    ) -> Job:
        with self._lock:
            output_root = str(Path(output_root).resolve())
            self._roots.add(Path(output_root))
            job_id = new_job_id()
            # Per-job scratch + outputs colocated with the global outputs dir.
            output_dir = output_root
            work_dir = os.path.join(output_root, "_scratch", job_id)
            os.makedirs(output_dir, exist_ok=True)
            os.makedirs(work_dir, exist_ok=True)
            created_at = time.time()
            job = Job(
                id=job_id,
                workflow_name=workflow_name,
                parameters=parameters,
                output_dir=output_dir,
                work_dir=work_dir,
                request_metadata={
                    "prompt_preprocess": {
                        "original_prompt": parameters.get("prompt", ""),
                        "enhanced_prompt": "", "enhancement_fallback": False,
                        "enhancement_error": "",
                    },
                    **dict(request_metadata or {}),
                },
                requested_at=created_at,
                expires_at=created_at + self._retention_seconds,
            )
            if self.archive_requests and input_request is not None:
                save_request(job, input_request)
            self._jobs[job_id] = job
            self._write_meta(job)
            return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(
        self,
        *,
        limit: int = 20,
        after: str | None = None,
        status: str | None = None,
    ) -> tuple[list[Job], bool]:
        with self._lock:
            sorted_jobs = sorted(self._jobs.values(), key=lambda j: j.requested_at, reverse=True)
            if status:
                sorted_jobs = [j for j in sorted_jobs if j.status == status]
            if after:
                for i, j in enumerate(sorted_jobs):
                    if j.id == after:
                        sorted_jobs = sorted_jobs[i + 1:]
                        break
            return sorted_jobs[:limit], len(sorted_jobs) > limit

    def delete(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and self._busy(job):
                raise ValueError("cannot delete a task while generation or preprocessing is running")
            job = self._jobs.pop(job_id, None)
        if job:
            self._purge_files(job)
        return job

    # ---------- status transitions ----------

    def mark_in_progress(self, job_id: str, gpu_index: int) -> bool:
        # Claim atomically so expiry/deletion cannot race dispatcher startup.
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "queued":
                return False
            self._set(job, status="in_progress", progress=0,
                      started_at=time.time(), gpu_index=gpu_index)
            self._write_meta(job)
            return True

    def set_request_metadata(self, job_id: str, metadata: dict[str, Any]) -> None:
        """Attach submit-time metadata (e.g. the prompt rewrite) to a job."""
        self._update(job_id, lambda j: self._set(
            j, request_metadata={**(j.request_metadata or {}), **metadata}
        ), prompt_changed="prompt_preprocess" in metadata)

    def set_stage(self, job_id: str, stage: str | None) -> None:
        """Update the fine-grained stage surfaced under ``metadata.stage``."""
        self._update(job_id, lambda j: self._set(j, stage=stage))

    def set_progress(self, job_id: str, progress: int) -> None:
        """Advance ``progress`` of a running job. Never decreases, never reaches
        100 (only ``mark_completed`` / ``mark_failed`` do that)."""
        def apply(j: Job) -> None:
            if j.status == "in_progress":
                self._set(j, progress=max(j.progress, min(int(progress), 99)))
        self._update(job_id, apply)

    def set_parameters(self, job_id: str, parameters: dict[str, Any]) -> None:
        """Replace the job's parameters dict (used after the async prompt rewrite
        swaps the enhanced prompt into the workflow input)."""
        self._update(job_id, lambda j: self._set(j, parameters=dict(parameters)))

    def mark_completed(self, job_id: str, artifacts: dict[str, Any]) -> None:
        self._update(job_id, lambda j: self._set(
            j,
            status="completed",
            progress=100,
            finished_at=time.time(),
            artifacts=artifacts,
            error=None,
            stage=None,
        ))

    def mark_failed(self, job_id: str, message: str, *, gpu_index: int | None = None,
                    code: str = "server_error", monitoring: dict[str, str] | None = None) -> None:
        def apply(j: Job) -> None:
            if monitoring is not None:
                j.request_metadata["monitoring"] = monitoring
            self._set(
                j,
                status="failed",
                progress=100,
                finished_at=time.time(),
                gpu_index=j.gpu_index if j.gpu_index is not None else gpu_index,
                error={"code": code, "message": message},
                stage=None,
            )
        self._update(job_id, apply)

    # ---------- reaping ----------

    def reap_expired(self, now: float | None = None) -> int:
        """Delete jobs whose ``expires_at`` has passed. Returns the count reaped."""
        now = time.time() if now is None else now
        expired: list[Job] = []
        with self._lock:
            for job_id, job in list(self._jobs.items()):
                if job.expires_at is not None and job.expires_at < now and not self._busy(job):
                    if self.archive_requests:
                        preserve_before_expiry(job, now)
                    expired.append(self._jobs.pop(job_id))
        for job in expired:
            self._purge_files(job)
        for root in tuple(self._roots):
            self._sweep_orphans(root, now)
            clean_request_archives(root, now)
        self.prune_uploads(now)
        return len(expired)

    @staticmethod
    def _busy(job: Job) -> bool:
        return job.status == "in_progress" or (job.status == "queued" and job.stage is not None)

    def _restore(self, root: Path) -> None:
        """Restore retained results; never replay work interrupted by a restart."""
        allowed = {item.name for item in fields(Job)}
        for path in root.glob("vid_*.json"):
            if path.is_symlink() or not _JOB_ID_RE.fullmatch(path.stem):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if raw.get("id") != path.stem or raw.get("status") not in {"queued", "in_progress", "completed", "failed"}:
                    raise ValueError("invalid task identity/status")
                created = float(raw["requested_at"])
                if not math.isfinite(created) or not isinstance(raw.get("parameters"), dict):
                    raise ValueError("invalid task timestamp/parameters")
                job = Job(**{key: value for key, value in raw.items() if key in allowed})
                job.output_dir = str(root)
                job.work_dir = str(root / "_scratch" / job.id)
                job.expires_at = created + self._retention_seconds
                job.artifacts = dict(job.artifacts or {})
                if job.artifacts.get("video_path"):
                    job.artifacts["video_path"] = str(root / (job.id + ".mp4"))
                job.request_metadata = dict(job.request_metadata or {})
                legacy = root / "_prompts" / (job.id + ".json")
                legacy_safe = not legacy.parent.is_symlink()
                if legacy_safe and legacy.is_file() and not legacy.is_symlink():
                    try:
                        record = json.loads(legacy.read_text(encoding="utf-8"))
                        if not isinstance(record, dict):
                            record = {}
                    except (OSError, ValueError):
                        logger.warning("ignoring invalid legacy prompt record %s", legacy)
                        record = {}
                    audit = dict(job.request_metadata.get("prompt_preprocess") or {})
                    audit.setdefault("original_prompt", record.get("prompt", job.parameters.get("prompt", "")))
                    for key in ("enhanced_prompt", "enhancement_fallback", "enhancement_error"):
                        audit.setdefault(key, record.get(key, "" if key != "enhancement_fallback" else False))
                    job.request_metadata["prompt_preprocess"] = audit
                if job.status in {"queued", "in_progress"}:
                    self._set(job, status="failed", stage=None, progress=100,
                              finished_at=time.time(), error={"code": "server_restarted", "message": "task interrupted by server restart"})
                self._jobs[job.id] = job
                if self._write_meta(job) and legacy_safe:
                    legacy.unlink(missing_ok=True)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                logger.exception("could not restore task %s", path)

    @staticmethod
    def _remove(path: Path) -> None:
        try:
            if path.is_symlink() or not path.is_dir():
                path.unlink(missing_ok=True)
            else:
                shutil.rmtree(path)
        except OSError:
            logger.exception("failed to remove %s", path)

    def _sweep_orphans(self, root: Path, now: float) -> None:
        # Only recognized generated names under the configured root. Never use
        # arbitrary source paths or artifact paths stored in metadata.
        cutoff = now - self._retention_seconds
        candidates = list(root.glob("vid_*"))
        for directory in ("_scratch", "_prompts"):
            parent = root / directory
            if parent.is_dir() and not parent.is_symlink():
                candidates.extend(parent.iterdir())
        for path in candidates:
            job_id = path.name.split(".", 1)[0]
            if not _JOB_ID_RE.fullmatch(job_id):
                continue
            # Root candidates may only be job JSON, MP4 or CLI logs.
            if path.parent == root and path.name not in {
                job_id + suffix for suffix in (".json", ".json.tmp", ".mp4", ".cli.log")
            }:
                continue
            with self._lock:
                retained = job_id in self._jobs
            if retained:
                continue
            try:
                if path.lstat().st_mtime < cutoff:
                    self._remove(path)
            except FileNotFoundError:
                pass

    @staticmethod
    def _input_paths(job: Job):
        params = job.parameters
        values = [params.get(key) for key in ("image", "last_image", "background_image", "audio_ref1", "audio_ref2")]
        values.extend(params.get("reference_images") or [])
        paths = (Path(value) for value in values if isinstance(value, str) and os.path.isabs(value))
        # Match the canonical shared root while preserving the upload entry itself for unlink.
        return {path.parent.resolve() / path.name for path in paths}

    def prune_uploads(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            protected = set().union(*(self._input_paths(job) for job in self._jobs.values()))
            for root in tuple(self._roots):
                directory = root / "_uploads"
                if not directory.is_dir() or directory.is_symlink():
                    continue
                for path in directory.iterdir():
                    if path not in protected and not path.is_dir() and path.lstat().st_mtime < now - self._retention_seconds:
                        self._remove(path)

    # ---------- iteration for supervision ----------

    def iter_active(self) -> Iterator[Job]:
        """Jobs currently believed to be in-flight (``in_progress``)."""
        with self._lock:
            yield from (j for j in self._jobs.values() if j.status == "in_progress")

    def all_jobs_snapshot(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    # ---------- internals ----------

    def _update(self, job_id: str, fn, *, prompt_changed=False) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            fn(job)
            if self._write_meta(job) and prompt_changed and self.archive_requests:
                save_rewrite(job)

    @staticmethod
    def _set(job: Job, **kwargs) -> None:
        for k, v in kwargs.items():
            setattr(job, k, v)

    @staticmethod
    def _meta_path(job: Job) -> str:
        return os.path.join(job.output_dir, f"{job.id}.json")

    def _write_meta(self, job: Job) -> bool:
        try:
            path = Path(self._meta_path(job))
            tmp = path.with_suffix(".json.tmp")
            tmp.unlink(missing_ok=True)
            tmp.write_text(json.dumps(asdict(job), indent=2, default=str), encoding="utf-8")
            os.replace(tmp, path)
            return True
        except Exception:
            logger.exception("failed to write job meta %s", job.id)
            return False

    def _purge_files(self, job: Job) -> None:
        if not _JOB_ID_RE.fullmatch(job.id):
            raise ValueError("invalid task id for cleanup")
        root = Path(job.output_dir).resolve()
        with self._lock:
            protected = set().union(*(self._input_paths(other) for other in self._jobs.values()))
            uploads = root / "_uploads"
            if not uploads.is_symlink():
                for path in self._input_paths(job):
                    if path.parent == uploads and path not in protected:
                        self._remove(path)
        for suffix in (".mp4", ".json.tmp", ".cli.log"):
            self._remove(root / (job.id + suffix))
        # Do not follow symlinked containers into another directory tree.
        for directory, name in (("_scratch", job.id), ("_prompts", job.id + ".json")):
            parent = root / directory
            if not parent.is_symlink():
                self._remove(parent / name)
        self._remove(root / (job.id + ".json"))
