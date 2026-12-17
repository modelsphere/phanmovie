import json
import os

from flask import Response
from app.cluster.store import Store
from app.config import get_settings
from phanmovie_service.preprocess import config_from_settings
from phanmovie_service.web import create_app


class Health:
    def __init__(self, store):
        self.store = store

    def nodes(self):
        with self.store.db() as conn:
            return conn.execute(
                """SELECT backend,detail,seen > now() - interval '30 seconds' AS live
                FROM pm_nodes WHERE coalesce(detail->>'pool','')=%s AND seen >= now() - interval '5 minutes'
                ORDER BY backend""",
                (self.store.workflow_pool,),
            ).fetchall()

    def worker_states(self):
        states = {}
        nodes = self.nodes()
        for node in nodes:
            detail = node["detail"]
            state = "busy" if not detail["free"] else "idle"
            if not node["live"] or not detail["ready"]:
                state = "dead"
            for gpu in detail["gpus"]:
                index = gpu if len(nodes) == 1 else len(states)
                states[str(index)] = state
        return states

    def queue_depths(self):
        states = self.worker_states()
        depths = dict.fromkeys(states, 0)
        if depths:
            with self.store.db() as conn:
                depths[next(iter(depths))] = conn.execute(
                    "SELECT count(*) AS n FROM pm_jobs WHERE COALESCE(pool,body->>'workflow_name')=%s AND phase='ready'",
                    (self.store.workflow_pool,),
                ).fetchone()["n"]
        return depths


def pool_task_metrics(conn, pools):
    rows = conn.execute(
        """SELECT pool, event, total FROM pm_pool_job_totals WHERE pool = ANY(%s)
           UNION ALL
           SELECT pool, status || '_24h', count(*) FROM pm_recent_completions
           WHERE pool = ANY(%s) AND finished_at BETWEEN extract(epoch FROM now() - interval '24 hours')
                                                    AND extract(epoch FROM now())
           GROUP BY pool, status""",
        (pools, pools),
    )
    totals = {(row["pool"], row["event"]): row["total"] for row in rows}
    submitted = [
        "# HELP phanmovie_pool_jobs_submitted_total Tasks accepted for this workflow pool.",
        "# TYPE phanmovie_pool_jobs_submitted_total counter",
    ]
    finished = [
        "# HELP phanmovie_pool_jobs_finished_total Tasks that reached a terminal status in this workflow pool.",
        "# TYPE phanmovie_pool_jobs_finished_total counter",
    ]
    recent = [
        "# HELP phanmovie_pool_completed_24h Tasks completed in this workflow pool in the last 24 hours, by terminal status.",
        "# TYPE phanmovie_pool_completed_24h gauge",
    ]
    for name in pools:
        label = f'pool={json.dumps(name)}'
        accepted = totals.get((name, "submitted"), 0)
        submitted.append(f'phanmovie_pool_jobs_submitted_total{{{label}}} {accepted}')
        for status, event in (("succeeded", "completed"), ("failed", "failed")):
            labels = f'{label},status="{status}"'
            total = totals.get((name, event), 0)
            last_day = totals.get((name, event + "_24h"), 0)
            finished.append(f'phanmovie_pool_jobs_finished_total{{{labels}}} {total}')
            recent.append(f'phanmovie_pool_completed_24h{{{labels}}} {last_day}')
    return submitted + finished + recent


def enhancer_attempt_metrics(conn, pools, configured_models):
    rows = conn.execute(
        """SELECT pool, model, result, total FROM pm_prompt_enhancer_attempt_totals
           WHERE pool = ANY(%s)""", (pools,),
    )
    totals = {(r["pool"], r["model"], r["result"]): r["total"] for r in rows}
    pairs = {(pool, model) for pool in pools for model in configured_models}
    pairs.update((pool, model) for pool, model, _ in totals)
    lines = [
        "# HELP phanmovie_prompt_enhancer_attempts_total Model requests by validated rewrite outcome.",
        "# TYPE phanmovie_prompt_enhancer_attempts_total counter",
    ]
    for pool, model in sorted(pairs):
        labels = f'pool={json.dumps(pool, ensure_ascii=False)},model={json.dumps(model, ensure_ascii=False)}'
        for result in ("succeeded", "failed"):
            lines.append(f'phanmovie_prompt_enhancer_attempts_total{{{labels},result="{result}"}} '
                         f'{totals.get((pool, model, result), 0)}')
    return lines


def cleanup_metrics(conn):
    rows = conn.execute("""
        SELECT kind, runs, removed, failures, lock_timeouts, duration_s,
               coalesce(extract(epoch FROM last_success), 0) AS last_success
        FROM pm_maintenance ORDER BY kind""").fetchall()
    lines = []
    for field, suffix, metric_type, help_text in (
        ("runs", "runs_total", "counter", "Scheduled cleanup batches."),
        ("removed", "removed_total", "counter", "Jobs, orphan paths or archive days removed."),
        ("failures", "failures_total", "counter", "Cleanup errors, including per-job failures."),
        ("lock_timeouts", "lock_timeouts_total", "counter", "Cleanup SQL lock timeouts."),
        ("duration_s", "duration_seconds", "gauge", "Duration of the latest cleanup batch."),
        ("last_success", "last_success_timestamp_seconds", "gauge", "Last successful cleanup time, or zero."),
    ):
        name = "phanmovie_cleanup_" + suffix
        lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} {metric_type}"])
        for row in rows:
            lines.append(f'{name}{{kind={json.dumps(row["kind"])}}} {row[field]}')
    return lines


def api():
    settings = get_settings()
    store = Store(settings, role="api")
    store.migrate()
    app = create_app(settings, job_store=store)
    health = Health(store)
    app.extensions.update(durable_queue=True, cluster_health=health)
    pools = [store.workflow_pool] if store.workflow_pool else sorted(app.extensions["workflow_registry"])
    enhancer_models = {candidate.model for candidate in config_from_settings(settings).candidates()}

    @app.get("/readyz")
    def ready():
        try:
            with store.db(timeout=1) as conn:
                conn.execute("SET LOCAL lock_timeout='1s'; SET LOCAL statement_timeout='2s'")
                conn.execute("SELECT id FROM pm_jobs LIMIT 0")
            if not os.access(store.root, os.W_OK | os.R_OK):
                raise OSError("shared output unavailable")
        except Exception:
            return {"ready": False}, 503
        return {"ready": True}

    @app.get("/metrics")
    def metrics():
        with store.db() as conn:
            pool_metrics = pool_task_metrics(conn, pools)
            attempts = enhancer_attempt_metrics(conn, pools, enhancer_models)
            cleanup = cleanup_metrics(conn)
            totals = {
                r["event"]: r["total"]
                for r in conn.execute("SELECT event, total FROM pm_job_totals")
            }
            rewrites = {
                (r["pool"], r["result"]): r["total"]
                for r in conn.execute(
                    "SELECT pool, result, total FROM pm_prompt_rewrite_totals WHERE pool = ANY(%s)",
                    (pools,),
                )
            }
            rows = conn.execute(
                """SELECT phase,count(*) AS n FROM pm_jobs GROUP BY phase"""
            ).fetchall()
            pool_jobs = conn.execute(
                """SELECT count(*) FILTER (WHERE phase='ready') AS ready,
                       count(*) FILTER (WHERE phase='execute') AS executing
                   FROM pm_jobs WHERE COALESCE(pool,body->>'workflow_name')=%s AND phase IN ('ready','execute')""",
                (store.workflow_pool,),
            ).fetchone()
            stats = conn.execute("""SELECT coalesce(sum(greatest(0,submissions-1)),0) AS retries, coalesce(sum(takeovers),0) AS takeovers,
                coalesce(extract(epoch from now())-min(created) FILTER (WHERE phase='ready'),0) AS wait,
                count(*) FILTER (WHERE phase='execute' AND lease<=now()) AS expired,
                count(*) FILTER (WHERE body->>'status'='failed') AS failed FROM pm_jobs""").fetchone()
        lines = [f'phanmovie_jobs{{phase="{r["phase"]}"}} {r["n"]}' for r in rows]
        lines.extend(pool_metrics)
        lines.extend(attempts)
        lines.extend(cleanup)
        pool = json.dumps(store.workflow_pool or "unassigned")
        lines.extend(
            [
                "# HELP phanmovie_jobs_submitted_total Tasks accepted into the shared database.",
                "# TYPE phanmovie_jobs_submitted_total counter",
                f'phanmovie_jobs_submitted_total {totals.get("submitted", 0)}',
                "# HELP phanmovie_jobs_finished_total Tasks that reached a terminal status.",
                "# TYPE phanmovie_jobs_finished_total counter",
                f'phanmovie_jobs_finished_total{{status="succeeded"}} {totals.get("completed", 0)}',
                f'phanmovie_jobs_finished_total{{status="failed"}} {totals.get("failed", 0)}',
                "# HELP phanmovie_pool_ready_jobs Jobs in this workflow pool waiting for an executor.",
                "# TYPE phanmovie_pool_ready_jobs gauge",
                f'phanmovie_pool_ready_jobs{{pool={pool}}} {pool_jobs["ready"]}',
                "# HELP phanmovie_pool_executing_jobs Jobs in the execute phase for this workflow pool.",
                "# TYPE phanmovie_pool_executing_jobs gauge",
                f'phanmovie_pool_executing_jobs{{pool={pool}}} {pool_jobs["executing"]}',
                "# HELP phanmovie_prompt_rewrites_total Jobs with a committed prompt rewrite result.",
                "# TYPE phanmovie_prompt_rewrites_total counter",
            ]
        )
        for name in pools:
            for result in ("rewritten", "fallback"):
                lines.append(
                    f'phanmovie_prompt_rewrites_total{{pool={json.dumps(name)},result="{result}"}} '
                    f'{rewrites.get((name, result), 0)}'
                )
        lines.extend(
            [
                f"phanmovie_retained_takeovers {stats['takeovers']}",
                f"phanmovie_retained_resubmissions {stats['retries']}",
                f"phanmovie_oldest_ready_seconds {stats['wait']}",
                f"phanmovie_expired_execution_leases {stats['expired']}",
                f"phanmovie_retained_failures {stats['failed']}",
            ]
        )
        states = health.worker_states()
        for state in ("idle", "busy", "dead"):
            lines.append(
                f'phanmovie_gpus{{state="{state}"}} {list(states.values()).count(state)}'
            )
        return Response(
            "\n".join(lines) + "\n",
            content_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return app
