"""Supervisor that forks a one-shot CLI process per job.

Replaces the long-lived `worker_main` model. Architecture:

    Flask main (no CUDA)
      │
      │  POST /api/v3/contents/generations/tasks
      ▼
    JobStore (in-memory dict)
      │
      │  submit(job)
      ▼
    Per-GPU queue + one dispatcher thread per GPU
      │  (queue.put → thread picks → spawn)
      ▼
    subprocess.Popen(["python3", "-m", "phanmovie_executor.worker.cli_runner"], stdin=PIPE)
      │  pickles JobMessage + settings into stdin
      ▼
    one-shot CLI (python3 -m phanmovie_executor.pipelines.ti2vid …)
      │  Popen exit → dispatcher marks GPU free, picks next from queue
      ▼
    outputs/<job_id>.mp4

Each GPU has a single queue + at most one running CLI process at a time.
Memory behaviour matches the official CLI; no persistent worker state.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
from pathlib import Path
import pickle
import queue as stdlib_queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from app.cluster.access_log import maintain_access_log
from app.cluster.attempts import EXECUTOR_SHUTDOWN
from app.cluster.monitoring import gpu_code, issue
from app.jobs import JobStore
from app.recipe import settings_snapshot as _settings_snapshot
from phanmovie_executor.progress import CliLogProgress
from phanmovie_executor.worker.cli_runner import has_entrypoint
from phanmovie_executor.worker.messages import JobMessage

logger = logging.getLogger(__name__)


class ExecutorShutdown(RuntimeError):
    """The drain deadline interrupted this attempt; another executor can retry."""


class _GpuLane:
    """Per-GPU queue + dispatcher thread state."""

    def __init__(self, gpu_index: int, queue: stdlib_queue.Queue | None = None) -> None:
        self.gpu_index = gpu_index
        self.queue = queue if queue is not None else stdlib_queue.Queue()
        self.current_proc: subprocess.Popen | None = None
        self.current_job_id: str | None = None
        self.lock = threading.Lock()

    def busy(self) -> bool:
        with self.lock:
            return self.current_proc is not None


class Supervisor:
    """Owns one queue per GPU and one dispatcher thread per GPU."""

    def __init__(self, settings, job_store: JobStore) -> None:
        self._settings = settings
        self._jobs = job_store
        self._gpu_ids = settings.gpu_indices()
        if not self._gpu_ids:
            raise ValueError("PHANMOVIE_GPU_IDS must include at least one GPU")
        self._lanes = self._make_lanes()
        self._rr = itertools.count()
        self._stop = threading.Event()
        self._dispatchers: list[threading.Thread] = []
        self._reaper: threading.Thread | None = None
        self._started = threading.Event()

    def _make_lanes(self) -> dict[int, _GpuLane]:
        return {gpu: _GpuLane(gpu) for gpu in self._gpu_ids}

    # ---------- lifecycle ----------

    def start(self) -> None:
        logger.info(
            "supervisor starting; gpus=%s workflows cli-runner", self._gpu_ids,
        )
        for g in self._lanes:
            t = threading.Thread(
                target=self._dispatch_loop,
                args=(g,),
                name=f"dispatcher-gpu{g}",
                daemon=True,
            )
            t.start()
            self._dispatchers.append(t)
        self._reaper = threading.Thread(
            target=self._reaper_loop, name="supervisor-reaper", daemon=True,
        )
        self._reaper.start()
        self._started.set()
        logger.info("supervisor ready; gpu lanes=%d", len(self._lanes))

    def shutdown(self, *, grace: float = 10.0) -> None:
        self._stop.set()
        for lane in self._lanes.values():
            try:
                lane.queue.put_nowait(None)  # type: ignore[arg-type]
            except stdlib_queue.Full:
                pass
        deadline = time.monotonic() + grace
        for lane in self._lanes.values():
            with lane.lock:
                proc = lane.current_proc
            if proc is not None:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    pass
                self._terminate_process_group(proc)

    # ---------- submission ----------

    def submit(self, job) -> str:
        # validate that the workflow has a runnable entrypoint
        if not has_entrypoint(job.workflow_name):
            raise ValueError(f"no entrypoint registered for workflow {job.workflow_name!r}")

        # Snapshot the latest (potentially prompt-rewritten) parameters.
        fresh = self._jobs.get(job.id)
        parameters = dict((fresh or job).parameters)
        msg = JobMessage(
            job_id=job.id,
            workflow_name=job.workflow_name,
            parameters=parameters,
            output_dir=job.output_dir,
            work_dir=job.work_dir,
        )
        self._enqueue(msg)
        return job.id

    def _enqueue(self, msg: JobMessage) -> None:
        lane = self._pick_lane()
        lane.queue.put(msg)
        logger.info("queued job=%s workflow=%s → gpu=%s (depth=%d)",
                    msg.job_id, msg.workflow_name, lane.gpu_index, lane.queue.qsize())

    # ---------- introspection ----------

    def queue_depths(self) -> dict[int, int]:
        return {g: lane.queue.qsize() for g, lane in self._lanes.items()}

    def worker_states(self) -> dict[int, str]:
        """Compat shim for /healthz: report lane state as if each lane were a worker."""
        out: dict[int, str] = {}
        for g, lane in self._lanes.items():
            with lane.lock:
                proc = lane.current_proc
            if proc is None:
                out[g] = "idle"
            elif proc.poll() is None:
                out[g] = "busy"
            else:
                out[g] = "alive"  # finished, not yet swept
        return out

    # ---------- lane scheduling ----------

    def _pick_lane(self) -> _GpuLane:
        """Pick the least-loaded lane among currently idle ones; else round-robin."""
        idle = [lane for lane in self._lanes.values() if not lane.busy()]
        pool = idle if idle else list(self._lanes.values())
        least = min(pool, key=lambda l: l.queue.qsize())
        return least

    # ---------- per-GPU dispatch loop ----------

    def _dispatch_loop(self, gpu_index: int) -> None:
        lane = self._lanes[gpu_index]
        while not self._stop.is_set():
            try:
                item = lane.queue.get(timeout=1.0)
            except stdlib_queue.Empty:
                continue
            if item is None:
                logger.info("gpu %s: dispatcher exiting", gpu_index)
                return
            assert isinstance(item, JobMessage)
            try:
                self._run_job_on_gpu(gpu_index, item)
            except Exception as exc:
                # Last line of defence: one broken job must not kill a GPU lane.
                logger.exception("gpu %s: unexpected dispatcher error", gpu_index)
                self._jobs.mark_failed(item.job_id, f"dispatcher failed: {exc}", gpu_index=gpu_index)

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen) -> None:
        """Stop the runner AND its inference child before reusing the GPU.

        Runners start a new session; nested CLI processes inherit this group.
        Escalate even if the runner exits after SIGTERM: its child may ignore it.
        """
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            proc.wait()
            return
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=2.0)

    def _run_job_on_gpu(self, gpu_index: int, msg: JobMessage) -> None:
        lane = self._lanes[gpu_index]
        error = None
        error_code = "server_error"
        monitor_code = "E4003"
        artifacts = None
        try:
            if not self._jobs.mark_in_progress(msg.job_id, gpu_index=gpu_index):
                return  # expired/deleted before the dispatcher claimed it
            with lane.lock:
                lane.current_job_id = msg.job_id
            artifacts = self._execute_job_on_gpu(gpu_index, msg)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            if isinstance(exc, ExecutorShutdown):
                error_code = EXECUTOR_SHUTDOWN
            else:
                job = self._jobs.get(msg.job_id)
                monitor_code = gpu_code(exc, validating=job is not None and job.stage == "validating")
            logger.exception("gpu %s: job=%s failed", gpu_index, msg.job_id)
        finally:
            with lane.lock:
                proc = lane.current_proc
            try:
                if proc is not None:
                    self._terminate_job_process(lane, proc)
            except Exception as exc:
                logger.exception("gpu %s: failed to clean up job=%s", gpu_index, msg.job_id)
                if error is None:
                    monitor_code = gpu_code(exc)
                error = f"{error or 'process cleanup failed'}; cleanup: {exc}"
            finally:
                with lane.lock:
                    lane.current_proc = None
                    lane.current_job_id = None
            if error is not None:
                self._jobs.mark_failed(msg.job_id, error, gpu_index=gpu_index, code=error_code,
                                       monitoring=issue(monitor_code))
            elif artifacts is not None:
                self._jobs.mark_completed(msg.job_id, artifacts)

    def _terminate_job_process(self, lane: _GpuLane, proc: subprocess.Popen) -> None:
        self._terminate_process_group(proc)

    def _execute_job_on_gpu(
        self, gpu_index: int, msg: JobMessage, *, deadline: float | None = None,
    ) -> dict[str, Any]:
        lane = self._lanes[gpu_index]
        payload = {"msg": msg, "settings": _settings_snapshot(self._settings)}
        blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        log_path = os.path.join(msg.output_dir, f"{msg.job_id}.cli.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        env = self._worker_env((gpu_index,))
        argv = [sys.executable, "-m", "phanmovie_executor.worker.cli_runner",
                "--log-path", log_path, "--extra-env", "{}"]
        logger.info("gpu %s: spawning job=%s", gpu_index, msg.job_id)
        with open(log_path, "ab") as log_sink:
            with lane.lock:
                if self._stop.is_set():
                    raise RuntimeError("service is shutting down")
                if deadline is None:
                    deadline = time.monotonic() + self._settings.ltx_timeout
                self._remaining(deadline)
                proc = subprocess.Popen(
                    argv, stdin=subprocess.PIPE, stdout=log_sink,
                    stderr=subprocess.STDOUT, env=env, start_new_session=True,
                )
                lane.current_proc = proc
            # Send separately so a blocked stdin write cannot bypass LTX_TIMEOUT.
            sender_errors = []

            def send_payload():
                try:
                    proc.stdin.write(blob)
                    proc.stdin.close()
                except (BrokenPipeError, ValueError):
                    pass  # exit code/output checks report a dead child below
                except Exception as exc:
                    sender_errors.append(exc)
                finally:
                    try:
                        proc.stdin.close()
                    except (OSError, ValueError):
                        pass

            sender = threading.Thread(target=send_payload, daemon=True,
                                      name=f"stdin-{msg.job_id}")
            sender.start()
            rc = self._wait_with_stage_mirror(proc.poll, msg, log_path, deadline=deadline)
            sender.join(timeout=1.0)
            if sender_errors:
                raise RuntimeError(f"failed to send task payload: {sender_errors[0]}")
        if rc != 0:
            tail = self._log_tail(log_path)
            raise RuntimeError(f"cli_runner exited rc={rc}\n{tail}")
        return self._validated_artifacts(gpu_index, msg, log_path, deadline)

    @staticmethod
    def _worker_env(gpu_ids: tuple[int, ...]) -> dict[str, str]:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = project_root
        return env

    def _validated_artifacts(self, gpu_index, msg, log_path, deadline) -> dict[str, Any]:
        mp4 = os.path.join(msg.output_dir, f"{msg.job_id}.mp4")
        self._jobs.set_stage(msg.job_id, "validating")
        self._validate_output(mp4, msg, deadline=deadline)
        artifacts = {
            "video_path": mp4, "audio_path": None, "thumbnail_path": None,
            "metadata": {"workflow": msg.workflow_name, "cli_log": log_path,
                         "gpu_index": gpu_index, "cli_rc": 0,
                         "mp4_bytes": os.path.getsize(mp4)},
        }
        logger.info("gpu %s: job=%s output validated", gpu_index, msg.job_id)
        return artifacts

    @staticmethod
    def _log_tail(log_path: str) -> str:
        try:
            with open(log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 4096))
                return fh.read().decode("utf-8", errors="replace")
        except OSError:
            return "(task log unavailable)"

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"inference exceeded LTX_TIMEOUT={self._settings.ltx_timeout:g}s")
        return remaining

    def _validate_output(self, path: str, msg: JobMessage, *, deadline: float) -> None:
        """Require a readable, sufficiently long video and decode all AV streams."""
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            raise ValueError(f"invalid video output: missing or empty MP4 at {path}")

        def run(argv):
            try:
                result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                                        text=True, timeout=self._remaining(deadline))
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(
                    f"output validation exceeded LTX_TIMEOUT={self._settings.ltx_timeout:g}s"
                ) from exc
            if result.returncode:
                raise ValueError(f"invalid video output: {argv[0]}: {result.stderr[-4096:]}")
            return result.stdout

        info = json.loads(run([
            "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path,
        ]))
        video = next((stream for stream in info.get("streams", [])
                      if stream.get("codec_type") == "video"), None)
        if video is None or video.get("width", 0) <= 0 or video.get("height", 0) <= 0:
            raise ValueError("invalid video output: no video stream")
        duration = float(video.get("duration") or info.get("format", {}).get("duration") or 0)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid video output: missing/invalid duration")
        params = msg.parameters
        fps = float(params.get("fps") or 24)
        expected = (params["num_frames"] / fps if params.get("num_frames") is not None
                    else params.get("seconds"))
        if expected is not None and duration < float(expected) - max(0.25, 2 / fps):
            raise ValueError(f"invalid video output: duration {duration:g}s shorter than expected {expected:g}s")
        progress = run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
            "-i", path, "-map", "0:v:0", "-map", "0:a?", "-progress", "pipe:1",
            "-nostats", "-f", "null", "-",
        ])
        decoded = max((int(line.partition("=")[2]) for line in progress.splitlines()
                       if line.startswith("frame=")), default=0)
        declared = video.get("nb_frames")
        if decoded <= 0 or (declared not in (None, "N/A") and decoded < int(declared)):
            raise ValueError("invalid video output: incomplete decoded video frames")

    # ---------- stage mirroring ----------

    #: Stage-file poll cadence (seconds). 200 ms is a compromise between
    #: latency (the UI polls every 4 s, so any value < 2 s lands within one
    #: poll) and overhead (a stat call on every loop iteration per active job).
    _STAGE_POLL_INTERVAL_S = 0.2

    def _wait_with_stage_mirror(self, poll, msg: JobMessage, log_path: str, *, deadline: float) -> int:
        """Wait for the CLI process or resident reply while mirroring progress.

        GPU-side pipelines that own their own progress reporting (currently:
        ``msr_two_stages``) drop an atomically-renamed JSON marker at each
        stage boundary (see ``phanmovie_executor.pipelines.msr.run._write_stage``). We mirror
        the latest stage onto the job so V3 task polling exposes it
        under ``metadata.stage``. All workflows share the same deadline even
        when no stage file is emitted.

        The same loop also tails ``log_path`` (the child's ``cli.log``) to derive
        a weighted 0-99 ``progress`` while the job runs; see
        :class:`phanmovie_executor.progress.CliLogProgress`.
        """
        stage_path = os.path.join(msg.work_dir, "stage.json")
        last_stage: str | None = None
        tracker = CliLogProgress(log_path)
        last_progress = 0
        cancel = getattr(self, "cancel_event", None)
        shutdown = getattr(self, "shutdown_event", None)
        while True:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("execution cancelled")
            rc = poll()
            if rc is None and shutdown is not None and shutdown.is_set():
                raise ExecutorShutdown("executor stopped during inference")
            try:
                cur_progress = tracker.poll()
                if cur_progress != last_progress:
                    last_progress = cur_progress
                    self._jobs.set_progress(msg.job_id, cur_progress)
            except Exception:
                logger.exception("failed to mirror progress for job=%s", msg.job_id)
            try:
                with open(stage_path, "rb") as fh:
                    cur = json.load(fh).get("stage")
                if isinstance(cur, str) and cur != last_stage:
                    last_stage = cur
                    try:
                        self._jobs.set_stage(msg.job_id, cur)
                    except Exception:
                        logger.exception("failed to mirror stage=%s for job=%s", cur, msg.job_id)
            except (OSError, json.JSONDecodeError, AttributeError):
                pass
            if rc is not None:
                return rc
            time.sleep(min(self._STAGE_POLL_INTERVAL_S, self._remaining(deadline)))

    # ---------- reaper thread ----------

    def _reaper_loop(self) -> None:
        interval = self._settings.reaper_interval_s
        while not self._stop.wait(timeout=interval):
            try:
                reaped = self._jobs.reap_expired()
                if reaped:
                    logger.info("reaper removed %d expired jobs", reaped)
                maintain_access_log(Path(self._settings.output_dir))
            except Exception:
                logger.exception("reaper error")


# ---------------------------------------------------------------------------
# Singleton accessors (same shape the API uses today)
# ---------------------------------------------------------------------------


_global_supervisor: Supervisor | None = None


def init_supervisor(settings, job_store: JobStore) -> Supervisor:
    global _global_supervisor
    if _global_supervisor is not None:
        return _global_supervisor
    if settings.pool:
        from phanmovie_executor.pool_supervisor import PoolSupervisor

        _global_supervisor = PoolSupervisor(settings, job_store)
    elif settings.execution_mode == "dual_gpu_shared_dev":
        from phanmovie_executor.shared_dev_supervisor import SharedDevSupervisor

        _global_supervisor = SharedDevSupervisor(settings, job_store)
    else:
        _global_supervisor = Supervisor(settings, job_store)
    _global_supervisor.start()
    return _global_supervisor


def get_supervisor() -> Supervisor:
    if _global_supervisor is None:
        raise RuntimeError("supervisor not initialized; call init_supervisor at app startup")
    return _global_supervisor


def shutdown_supervisor() -> None:
    global _global_supervisor
    if _global_supervisor is not None:
        _global_supervisor.shutdown()
        _global_supervisor = None
