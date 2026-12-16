"""Restrict a named executor to one workflow and report its on-demand worker state."""

from phanmovie_executor.shared_dev_supervisor import SharedDevSupervisor


class PoolSupervisor(SharedDevSupervisor):
    def __init__(self, settings, store):
        super().__init__(settings, store)
        if len(self._lanes) != 1:
            raise ValueError("configure one GPU pair per named executor")
        self._lane = next(iter(self._lanes.values()))

    def resident_health(self):
        lane = self._lane
        with lane.lock:
            proc = lane.resident_proc
            alive = proc is not None and proc.poll() is None
            return {
                "pool": self._settings.pool,
                "warmed": alive and lane.loads is not None,
                "worker_pid": proc.pid if alive else None,
                "process_starts": lane.starts,
                "component_loads": (lane.loads or {}) if alive else {},
            }

    def _execute_job_on_gpu(self, gpu_index, msg):
        if msg.workflow_name != self._settings.pool:
            raise ValueError("request belongs to another pool")
        return super()._execute_job_on_gpu(gpu_index, msg)
