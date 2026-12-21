import json
import os
from collections import Counter

from flask import Response
from app.cluster.monitoring import ENHANCER_ERRORS, ERROR_STAGES, NSFW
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


def pool_task_metrics(conn, pools, warnings):
    rows = conn.execute(
        """SELECT pool, event, total FROM pm_pool_job_totals WHERE pool = ANY(%s)
           UNION ALL
           SELECT pool, (CASE WHEN monitor_code=%s THEN 'warning' ELSE status END) || '_24h',
                  count(*) FROM pm_recent_completions
           WHERE pool = ANY(%s) AND finished_at BETWEEN extract(epoch FROM now() - interval '24 hours')
                                                    AND extract(epoch FROM now())
           GROUP BY 1, 2""",
        (pools, NSFW, pools),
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
        totals[name, "warning"] = warnings[name]
        totals[name, "failed"] = totals.get((name, "failed"), 0) - warnings[name]
        for status, event in (("succeeded", "completed"), ("failed", "failed"), ("warning", "warning")):
            labels = f'{label},status="{status}"'
            total = totals.get((name, event), 0)
            last_day = totals.get((name, event + "_24h"), 0)
            finished.append(f'phanmovie_pool_jobs_finished_total{{{labels}}} {total}')
            recent.append(f'phanmovie_pool_completed_24h{{{labels}}} {last_day}')
    return submitted + finished + recent


def _counter(name, description, labels, totals):
    yield f"# HELP {name} {description}"
    yield f"# TYPE {name} counter"
    for values, total in sorted(totals.items()):
        fields = ",".join(f"{key}={json.dumps(value, ensure_ascii=False)}"
                          for key, value in zip(labels, values, strict=True))
        yield f"{name}{{{fields}}} {total}"


def issue_metrics(conn, pools, models):
    # Seed known series at zero so the first error after a clean scrape is visible.
    # Retain counters for historical models even after configuration changes.
    warnings = Counter()
    rejections, errors = {}, {}
    for pool in pools:
        for model in (*models, "unknown"):
            rejections[pool, model, NSFW] = 0
        for code, stage in ERROR_STAGES.items():
            for model in ((*models, "unknown") if stage == "enhancer" else ("none",)):
                errors[pool, stage, model, code] = 0
    # Global job totals cover every pool, even on a pool-specific API.
    for row in conn.execute("SELECT pool, model, code, total FROM pm_task_issue_totals"):
        pool, model, code = row["pool"], row["model"], row["code"]
        if code == NSFW:
            warnings[pool] += row["total"]
            if pool in pools:
                rejections[pool, model, code] = row["total"]
        elif pool in pools and code in ERROR_STAGES:
            errors[pool, ERROR_STAGES[code], model, code] = row["total"]
    lines = list(_counter("phanmovie_nsfw_rejections_total", "Terminal NSFW rejections (warning).",
                          ("pool", "model", "code"), rejections))
    lines.extend(_counter("phanmovie_task_errors_total", "Terminal task errors excluding NSFW.",
                          ("pool", "stage", "model", "code"), errors))
    return warnings, lines


def enhancer_attempt_metrics(conn, pools, models):
    results = ("succeeded", "failed", "warning")
    attempts = {(p, m, r): 0 for p in pools for m in models for r in results}
    errors = {(p, m, c): 0 for p in pools for m in models for c in ENHANCER_ERRORS}
    switches = {(p, a, b, r): 0 for p in pools for a, b in zip(models, models[1:])
                if a != b for r in results}
    for row in conn.execute("""SELECT pool, model, result, total FROM pm_prompt_enhancer_attempt_totals
                               WHERE pool = ANY(%s)""", (pools,)):
        for result in results:
            attempts.setdefault((row["pool"], row["model"], result), 0)
        attempts[row["pool"], row["model"], row["result"]] = row["total"]
    for row in conn.execute("""SELECT pool, model, code, total FROM pm_enhancer_attempt_error_totals
                               WHERE pool = ANY(%s)""", (pools,)):
        errors[row["pool"], row["model"], row["code"]] = row["total"]
    for row in conn.execute("""SELECT pool, from_model, to_model, result, total FROM pm_enhancer_fallback_totals
                               WHERE pool = ANY(%s)""", (pools,)):
        switches[row["pool"], row["from_model"], row["to_model"], row["result"]] = row["total"]
    yield from _counter("phanmovie_prompt_enhancer_attempts_total", "Model requests by validated rewrite outcome.",
                        ("pool", "model", "result"), attempts)
    yield from _counter("phanmovie_enhancer_attempt_errors_total", "Failed model requests excluding NSFW.",
                        ("pool", "model", "code"), errors)
    yield from _counter("phanmovie_enhancer_fallback_total", "Model switches by destination model outcome.",
                        ("pool", "from_model", "to_model", "result"), switches)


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
    enhancer_models = [candidate.model for candidate in config_from_settings(settings).candidates()]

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
            # Read raw lifecycle totals and issue counters from one consistent snapshot.
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            warnings, issues = issue_metrics(conn, pools, enhancer_models)
            pool_metrics = pool_task_metrics(conn, pools, warnings)
            attempts = list(enhancer_attempt_metrics(conn, pools, enhancer_models))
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
                count(*) FILTER (WHERE body->>'status'='failed' AND
                    body #>> '{request_metadata,monitoring,code}' IS DISTINCT FROM %s) AS failed
                FROM pm_jobs""", (NSFW,)).fetchone()
        lines = [
            "# HELP phanmovie_jobs Retained jobs by scheduling phase.",
            "# TYPE phanmovie_jobs gauge",
        ]
        lines.extend(f'phanmovie_jobs{{phase="{r["phase"]}"}} {r["n"]}' for r in rows)
        lines.extend(pool_metrics)
        lines.extend(issues)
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
                f'phanmovie_jobs_finished_total{{status="failed"}} {totals.get("failed", 0) - sum(warnings.values())}',
                f'phanmovie_jobs_finished_total{{status="warning"}} {sum(warnings.values())}',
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
                "# HELP phanmovie_retained_takeovers Lease takeovers for retained jobs.",
                "# TYPE phanmovie_retained_takeovers gauge",
                f"phanmovie_retained_takeovers {stats['takeovers']}",
                "# HELP phanmovie_retained_resubmissions Additional submissions for retained jobs.",
                "# TYPE phanmovie_retained_resubmissions gauge",
                f"phanmovie_retained_resubmissions {stats['retries']}",
                "# HELP phanmovie_oldest_ready_seconds Age of the oldest ready job in seconds.",
                "# TYPE phanmovie_oldest_ready_seconds gauge",
                f"phanmovie_oldest_ready_seconds {stats['wait']}",
                "# HELP phanmovie_expired_execution_leases Execution leases past their deadline.",
                "# TYPE phanmovie_expired_execution_leases gauge",
                f"phanmovie_expired_execution_leases {stats['expired']}",
                "# HELP phanmovie_retained_failures Retained failed tasks excluding known NSFW rejections.",
                "# TYPE phanmovie_retained_failures gauge",
                f"phanmovie_retained_failures {stats['failed']}",
                "# HELP phanmovie_gpus GPUs by executor state.",
                "# TYPE phanmovie_gpus gauge",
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
