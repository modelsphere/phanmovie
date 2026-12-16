"""Dispatch one shared FIFO across resident GPU groups."""

from contextlib import suppress
import logging
import os
import pickle
from queue import Empty, Queue
import socket
import subprocess
import sys
import threading
import time

from phanmovie_executor.worker.pool_protocol import read_reply
from phanmovie_executor.supervisor import ExecutorShutdown, Supervisor, _GpuLane, _settings_snapshot

logger = logging.getLogger(__name__)


class _ResidentLane(_GpuLane):
    def __init__(self, gpu_ids, queue):
        super().__init__(gpu_ids[0], queue)
        self.gpu_ids = gpu_ids
        self.resident_proc = None
        self.resident_socket = None
        self.starts = 0
        self.loads = None
        self.dead = False


class SharedDevSupervisor(Supervisor):
    def __init__(self, settings, job_store):
        self._shared_queue = Queue()
        self._submission_lock = threading.Lock()
        super().__init__(settings, job_store)

    def _make_lanes(self):
        if (len(self._gpu_ids) % 2 or min(self._gpu_ids) < 0
                or len(set(self._gpu_ids)) != len(self._gpu_ids)):
            raise ValueError("dual_gpu_shared_dev requires an even number of distinct nonnegative GPU IDs")
        pairs = zip(self._gpu_ids[::2], self._gpu_ids[1::2], strict=True)
        return {pair[0]: _ResidentLane(pair, self._shared_queue) for pair in pairs}

    def _enqueue(self, msg):
        with self._submission_lock:
            if self._stop.is_set():
                raise RuntimeError("service is shutting down")
            if all(lane.dead for lane in self._lanes.values()):
                raise RuntimeError("no resident GPU worker is available")
            self._shared_queue.put(msg)
        logger.info("queued job=%s workflow=%s (depth=%d)",
                    msg.job_id, msg.workflow_name, self._shared_queue.qsize())

    def queue_depths(self):
        depths = dict.fromkeys(self._gpu_ids, 0)
        depths[self._gpu_ids[0]] = self._shared_queue.qsize()
        return depths

    def worker_states(self):
        states = {}
        for lane in self._lanes.values():
            with lane.lock:
                state = "dead" if lane.dead else "busy" if lane.current_job_id else "idle"
                states.update(dict.fromkeys(lane.gpu_ids, state))
        return states

    def _dispatch_loop(self, gpu_index):
        lane = self._lanes[gpu_index]
        try:
            while not lane.dead and not self._stop.is_set():
                msg = lane.queue.get()
                if msg is None:
                    return
                if self._stop.is_set():
                    self._jobs.mark_failed(msg.job_id, "service shut down before inference")
                    return
                try:
                    self._run_job_on_gpu(gpu_index, msg)
                except Exception as exc:
                    logger.exception("GPU group %s: dispatcher failed job=%s", lane.gpu_ids, msg.job_id)
                    self._jobs.mark_failed(msg.job_id, f"dispatcher failed: {exc}", gpu_index=gpu_index)
        finally:
            try:
                self._close_resident(lane)
            except (OSError, subprocess.TimeoutExpired):
                logger.exception("resident process on GPU group %s could not be stopped", lane.gpu_ids)
            if lane.dead:
                with self._submission_lock:
                    abandoned = self._drain_queue() if all(other.dead for other in self._lanes.values()) else []
                for msg in abandoned:
                    self._jobs.mark_failed(msg.job_id, "no resident GPU worker is available")

    def _drain_queue(self):
        pending = []
        while True:
            try:
                msg = self._shared_queue.get_nowait()
            except Empty:
                return pending
            if msg is not None:
                pending.append(msg)

    def shutdown(self, *, grace=10.0):
        with self._submission_lock:
            self._stop.set()
            pending = self._drain_queue()
            for _ in self._dispatchers:
                self._shared_queue.put(None)
        for msg in pending:
            self._jobs.mark_failed(msg.job_id, "service shut down before inference")

        deadline = time.monotonic() + grace
        for thread in self._dispatchers:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        for lane in self._lanes.values():
            try:
                self._close_resident(lane)
                with lane.lock:
                    if lane.current_proc is not None:
                        self._terminate_process_group(lane.current_proc)
            except (OSError, subprocess.TimeoutExpired):
                logger.exception("process on GPU group %s could not be stopped", lane.gpu_ids)
        for thread in self._dispatchers:
            thread.join(timeout=2.0)
        if self._reaper is not None:
            self._reaper.join(timeout=2.0)
        self._drain_queue()  # Remove sentinels for dispatchers that were not waiting.

    def _terminate_job_process(self, lane, proc):
        with lane.lock:
            try:
                self._terminate_process_group(proc)
            except (OSError, subprocess.TimeoutExpired):
                lane.dead = True
                raise

    def _execute_job_on_gpu(self, gpu_index, msg):
        deadline = time.monotonic() + self._settings.ltx_timeout
        lane = self._lanes[gpu_index]
        # Preserve the main branch's one-shot recipe for tail-frame and reference jobs.
        if msg.workflow_name != "ti2vid_two_stages" or msg.parameters.get("last_image"):
            self._close_resident(lane)
            return super()._execute_job_on_gpu(gpu_index, msg, deadline=deadline)

        log_path = os.path.join(msg.output_dir, f"{msg.job_id}.cli.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        logger.info("GPU group %s: running job=%s", lane.gpu_ids, msg.job_id)
        try:
            conn = self._resident_connection(lane, deadline)
            report = self._request_resident(conn, msg, log_path, deadline)
            with lane.lock:
                lane.loads = report["loads"]
            artifacts = self._validated_artifacts(gpu_index, msg, log_path, deadline)
        except Exception as exc:
            error_type = ExecutorShutdown if isinstance(exc, ExecutorShutdown) else RuntimeError
            try:
                self._close_resident(lane)
            except (OSError, subprocess.TimeoutExpired) as cleanup:
                raise error_type(f"{exc}; process cleanup failed: {cleanup}") from exc
            raise error_type(f"{exc}\n{self._log_tail(log_path)}") from exc
        artifacts["metadata"]["gpu_indices"] = list(lane.gpu_ids)
        return artifacts

    def _resident_connection(self, lane, deadline):
        proc = lane.resident_proc
        if proc is not None and proc.poll() is not None:
            self._close_resident(lane)
        with lane.lock:
            if self._stop.is_set():
                raise RuntimeError("service is shutting down")
            self._remaining(deadline)
            if lane.resident_socket is None:
                parent, child = socket.socketpair()
                env = self._worker_env(lane.gpu_ids)
                env["PYTHONUNBUFFERED"] = "1"
                try:
                    with child:
                        lane.resident_proc = subprocess.Popen(
                            [sys.executable, "-m", "phanmovie_executor.worker.resident", str(child.fileno())],
                            pass_fds=(child.fileno(),), env=env,
                            start_new_session=True,
                        )
                except BaseException:
                    parent.close()
                    raise
                lane.starts += 1
                lane.loads = None
                lane.resident_socket = parent
            return lane.resident_socket

    def _request_resident(self, conn, msg, log_path, deadline):
        payload = pickle.dumps(
            {"msg": msg, "settings": _settings_snapshot(self._settings), "log_path": log_path},
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        finished = threading.Event()
        errors = []
        report = {}

        def exchange():
            try:
                conn.sendall(payload)
                report.update(read_reply(conn))
            except Exception as exc:
                errors.append(exc)
            finally:
                finished.set()

        self._remaining(deadline)
        thread = threading.Thread(target=exchange, daemon=True, name=f"resident-{msg.job_id}")
        thread.start()
        self._wait_with_stage_mirror(lambda: 0 if finished.is_set() else None, msg, log_path, deadline=deadline)
        if errors:
            raise errors[0]

        return report

    def _close_resident(self, lane):
        with lane.lock:
            if lane.resident_socket is not None:
                with suppress(OSError):
                    lane.resident_socket.shutdown(socket.SHUT_RDWR)
                lane.resident_socket.close()
                lane.resident_socket = None
            if lane.resident_proc is not None:
                try:
                    self._terminate_process_group(lane.resident_proc)
                except (OSError, subprocess.TimeoutExpired):
                    lane.dead = True
                    raise
                lane.resident_proc = None
