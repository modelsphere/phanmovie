"""Track a remote execution independently of its GPU process."""

from ipaddress import ip_address
import logging
import os
import time

from psycopg.types.json import Jsonb
from uuid import uuid4

import httpx

from app.cluster.attempts import EXECUTOR_SHUTDOWN, attempt_dir, saved_result
from app.cluster.monitoring import DATABASE_ERRORS, GPU_ERRORS, GPU_OOM, issue
from app.cluster.store import LostLease


class Scheduler:
    def __init__(self, store):
        self.store = store
        backend = os.getenv("PHANMOVIE_EXECUTOR_URL")
        if backend:
            self.backend = backend.rstrip("/")
        else:
            ip = ip_address(os.environ["POD_IP"])
            host = f"[{ip}]" if ip.version == 6 else str(ip)
            self.backend = f"http://{host}:8100"
        self.poll = float(os.environ.get("PHANMOVIE_POLL_SECONDS", 2))
        self.limit = int(os.environ.get("PHANMOVIE_MAX_ATTEMPTS", 5))
        if not 0 < self.poll < store.seconds / 2 or self.limit < 1:
            raise ValueError("invalid polling interval or attempt limit")
        self.client = httpx.Client(
            headers={
                "Authorization": "Bearer " + os.environ["PHANMOVIE_INTERNAL_TOKEN"]
            },
            timeout=min(5.0, store.seconds / 4),
            trust_env=False,
        )

    def probe(self):
        r = self.client.get(self.backend + "/ready")
        r.raise_for_status()
        return r.json()

    def report_health(self, stop):
        # Keep reporting busy GPUs while this scheduler tracks a long job.
        while not stop.is_set():
            try:
                health = self.probe()
                with self.store.db() as conn:
                    conn.execute(
                        """INSERT INTO pm_nodes(backend,recipe,seen,detail) VALUES(%s,%s,now(),%s)
                        ON CONFLICT(backend) DO UPDATE SET seen=now(),recipe=excluded.recipe,detail=excluded.detail""",
                        (self.backend, health.get("recipe", ""), Jsonb(health)),
                    )
            except httpx.HTTPError:
                pass
            except Exception:
                logging.exception("executor heartbeat failed")
            stop.wait(5)

    def tick(self, stop, drain=None):
        # A runner is needed for a new submission. Finishing an older
        # execution (including a terminal receipt after drain) only needs DB/storage.
        phases = ["execute"]
        legacy_recipe = ""
        try:
            health = self.probe()
        except httpx.HTTPError:
            pass
        else:
            if (
                health["ready"]
                and health["free"]
                and health.get("pool", "") == self.store.workflow_pool
            ):
                phases.append("ready")
                # Pass through the opaque value only for admission to a pre-upgrade executor.
                legacy_recipe = health.get("recipe", "")
        if drain is not None and drain.is_set():
            return False
        row = self.store.claim(phases)
        if row is None:
            return False
        if row["phase"] == "ready" and drain is not None and drain.is_set():
            self.store.update(row, release=True)
            return False
        self.track(row, stop, legacy_recipe)
        return True

    def fail(self, row, message, code="E3004"):
        body = dict(
            row["body"],
            status="failed",
            stage=None,
            progress=100,
            finished_at=time.time(),
            error={"code": "server_error", "message": message},
            request_metadata={**row["body"]["request_metadata"], "monitoring": issue(code)},
        )
        self.store.update(row, release=True, phase="done", body=body)

    def replace(self, row, reason, *, was_running=False, code="E3004"):
        if row["submissions"] >= self.limit:
            self.fail(row, f"GPU submission limit reached ({self.limit}): {reason}", code)
            return
        logging.info("requeuing task %s attempt %s in pool %s: %s",
                     row["id"], row["attempt"], self.store.workflow_pool, reason)
        body = dict(row["body"], stage=None, gpu_index=None, error=None)
        if was_running or row["accepted"]:
            body.update(status="in_progress", started_at=body.get("started_at") or time.time())
        self.store.update(
            row, release=True, phase="ready", backend=None, attempt=None, accepted=False,
            recipe="", body=body,
        )

    def track(self, row, stop, legacy_recipe=""):
        fresh = row["phase"] == "ready"
        if fresh:
            if row["submissions"] >= self.limit:
                self.fail(row, "GPU submission limit reached")
                return
            self.store.update(
                row,
                phase="execute",
                recipe=legacy_recipe,
                attempt=uuid4(),
                backend=self.backend,
                submissions=row["submissions"] + 1,
                accepted=False,
            )
        url = f"{row['backend']}/jobs/{row['id']}/{row['attempt']}"
        if fresh:
            try:
                r = self.client.put(url, json={"token": str(row["token"])})
                if r.status_code == 409:  # explicit refusal before admission
                    self.store.update(
                        row,
                        release=True,
                        phase="ready",
                        backend=None,
                        attempt=None,
                        accepted=False,
                        submissions=row["submissions"] - 1,
                        recipe="",
                    )
                    return
                if (
                    r.status_code == 503
                    and r.headers.get("X-Phanmovie-Admission") == "refused"
                ):
                    code = r.headers.get("X-Phanmovie-Admission-Code")
                    self.replace(row, "executor temporarily refused submission",
                                 code=code if code in DATABASE_ERRORS else "E3004")
                    stop.wait(self.poll)
                    return
                if r.status_code == 412:
                    raise LostLease(row["id"])
                r.raise_for_status()
                self.store.update(row, accepted=True)
            except httpx.HTTPError:
                # The ID was reserved before sending. GET can resolve a lost response.
                logging.warning("uncertain GPU submission %s", row["attempt"])
        first = True
        directory = attempt_dir(self.store, row["id"], str(row["attempt"]))
        while not stop.is_set():
            missing = False
            try:
                response = self.client.get(url)
                missing = response.status_code in (404, 410)
                response.raise_for_status()
                result = response.json()
            except httpx.HTTPError:
                # A drained/crashed GPU process can have already validated and
                # saved the final result. The shared receipt identifies this attempt.
                result = saved_result(directory)
                # A lost PUT response can race a GET. While the first lease is
                # valid keep checking that same attempt rather than launching another.
                if result is None and ((missing and row["accepted"]) or (first and not fresh)):
                    self.replace(row, "original execution could not be recovered", code="E3005")
                    return
                if result is None:
                    with self.store.db() as conn:
                        current = conn.execute(
                            "SELECT 1 FROM pm_jobs WHERE id=%s AND token=%s AND lease>now()",
                            (row["id"], row["token"]),
                        ).fetchone()
                    if not current:
                        raise LostLease(row["id"])
            if result is not None:
                status = result["status"]
                if status == "failed" and (result.get("error") or {}).get("code") == EXECUTOR_SHUTDOWN:
                    self.replace(row, "executor shutdown interrupted generation", was_running=True)
                    return
                body = dict(row["body"])
                body.update(
                    gpu_index=result["gpu_index"],
                    stage=result["stage"],
                    progress=max(body["progress"], result["progress"]),
                )
                if status != "queued":
                    body["started_at"] = body.get("started_at") or time.time()
                    body["status"] = status
                if status in ("completed", "failed"):
                    if status == "failed":
                        code = result.get("monitor_code")
                        if code not in (*GPU_ERRORS, "E5001"):
                            # A pre-upgrade executor receipt only has the public error.
                            error = result.get("error") or {}
                            oom = error.get("code") == "gpu_out_of_memory" or GPU_OOM.search(error.get("message") or "")
                            code = "E4001" if oom else "E9999"
                        body["request_metadata"] = {**body["request_metadata"], "monitoring": issue(code)}
                    body.update(
                        finished_at=time.time(),
                        artifacts=result["artifacts"],
                        error=result["error"],
                    )
                    self.store.update(
                        row, release=True, phase="done", body=body, accepted=True
                    )
                    return
                changes = {"body": body} if body != row["body"] else {}
                self.store.update(row, accepted=True, **changes)
            first = False
            stop.wait(self.poll)
