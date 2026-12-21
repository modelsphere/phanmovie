"""Versioned queue schema. Existing, compatible queues need no job-table DDL."""

import logging
import re
import time

from psycopg.errors import LockNotAvailable

from app.cluster.monitoring import ENHANCER_ERRORS, ERROR_STAGES, NSFW


logger = logging.getLogger(__name__)
VERSION = 1


SCHEMA = """
CREATE TABLE IF NOT EXISTS pm_jobs (
    id text PRIMARY KEY, recipe text NOT NULL, body jsonb NOT NULL,
    created double precision NOT NULL, expires double precision NOT NULL,
    phase text NOT NULL CHECK (phase IN ('prepare','ready','execute','done','purge')),
    refs text[] NOT NULL DEFAULT '{}', token uuid, lease timestamptz,
    attempt uuid, backend text, accepted boolean NOT NULL DEFAULT false,
    submissions integer NOT NULL DEFAULT 0
);
ALTER TABLE pm_jobs ADD COLUMN IF NOT EXISTS takeovers integer NOT NULL DEFAULT 0;
-- Identify the preparation lease currently calling the prompt enhancer.
ALTER TABLE pm_jobs ADD COLUMN IF NOT EXISTS enhancer_token uuid;
-- NULL denotes an older writer. Named pools can route these jobs by their saved workflow.
ALTER TABLE pm_jobs ADD COLUMN IF NOT EXISTS pool text;
CREATE INDEX IF NOT EXISTS pm_schedule_pool ON pm_jobs((COALESCE(pool,body->>'workflow_name')), phase, created)
    WHERE phase IN ('prepare','ready','execute');
CREATE INDEX IF NOT EXISTS pm_expiry ON pm_jobs(expires);
CREATE INDEX IF NOT EXISTS pm_upload_refs ON pm_jobs USING gin(refs);
CREATE TABLE IF NOT EXISTS pm_nodes (
    backend text PRIMARY KEY, recipe text NOT NULL, seen timestamptz NOT NULL,
    detail jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS pm_job_totals (
    event text PRIMARY KEY, total bigint NOT NULL
);
-- Count committed lifecycle events across all writers, including older pods during rollout.
CREATE OR REPLACE FUNCTION pm_count_job_event() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    event_name text;
BEGIN
    IF TG_OP = 'INSERT' AND NEW.phase = 'prepare' THEN
        event_name := 'submitted';
    ELSIF TG_OP = 'UPDATE' AND OLD.phase <> 'done' AND NEW.phase = 'done' THEN
        event_name := NEW.body->>'status';
    END IF;
    IF event_name IN ('submitted', 'completed', 'failed') THEN
        INSERT INTO pm_job_totals(event, total) VALUES (event_name, 1)
        ON CONFLICT (event) DO UPDATE SET total = pm_job_totals.total + 1;
    END IF;
    RETURN NULL;
END;
$$;
DROP TRIGGER IF EXISTS pm_job_event ON pm_jobs;
CREATE TRIGGER pm_job_event AFTER INSERT OR UPDATE OF phase ON pm_jobs
    FOR EACH ROW EXECUTE FUNCTION pm_count_job_event();

CREATE TABLE IF NOT EXISTS pm_prompt_rewrite_totals (
    pool text NOT NULL, result text NOT NULL, total bigint NOT NULL,
    PRIMARY KEY (pool, result)
);
CREATE TABLE IF NOT EXISTS pm_prompt_enhancer_attempt_totals (
    pool text NOT NULL, model text NOT NULL, result text NOT NULL, total bigint NOT NULL,
    PRIMARY KEY (pool, model, result)
);
CREATE OR REPLACE FUNCTION pm_count_prompt_rewrite() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    audit jsonb := NEW.body #> '{request_metadata,prompt_preprocess}';
    rewrite_result text;
BEGIN
    IF audit->>'enhancement_fallback' = 'true' THEN
        rewrite_result := 'fallback';
    ELSIF coalesce(audit->>'enhanced_prompt', '') <> '' THEN
        rewrite_result := 'rewritten';
    ELSE
        RETURN NULL;
    END IF;
    INSERT INTO pm_prompt_rewrite_totals(pool, result, total)
    VALUES (NEW.body->>'workflow_name', rewrite_result, 1)
    ON CONFLICT (pool, result) DO UPDATE SET total = pm_prompt_rewrite_totals.total + 1;
    RETURN NULL;
END;
$$;
DROP TRIGGER IF EXISTS pm_prompt_rewrite ON pm_jobs;
CREATE TRIGGER pm_prompt_rewrite AFTER UPDATE OF phase ON pm_jobs
    FOR EACH ROW WHEN (OLD.phase = 'prepare' AND NEW.phase IN ('ready', 'done'))
    EXECUTE FUNCTION pm_count_prompt_rewrite();

CREATE TABLE IF NOT EXISTS pm_pool_job_totals (
    pool text NOT NULL, event text NOT NULL, total bigint NOT NULL,
    PRIMARY KEY (pool, event)
);
-- Job retention is based on creation time. Keep completions for a full day after finish.
CREATE TABLE IF NOT EXISTS pm_recent_completions AS
    SELECT id, body->>'workflow_name' AS pool, body->>'status' AS status,
           (body->>'finished_at')::float8 AS finished_at
    FROM pm_jobs WHERE body->>'status' IN ('completed', 'failed')
        AND (body->>'finished_at')::float8 >= extract(epoch FROM now() - interval '24 hours');
CREATE UNIQUE INDEX IF NOT EXISTS pm_recent_completions_id ON pm_recent_completions(id);
CREATE INDEX IF NOT EXISTS pm_recent_completions_time ON pm_recent_completions(finished_at);

-- Older pods can still reinstall pm_job_event during a rolling update.
CREATE OR REPLACE FUNCTION pm_count_pool_job_event() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    pool_name text := NEW.body->>'workflow_name';
    event_name text;
    finished float8;
BEGIN
    IF TG_OP = 'INSERT' AND NEW.phase = 'prepare' THEN
        event_name := 'submitted';
    ELSIF NEW.phase = 'done' AND (TG_OP = 'INSERT' OR OLD.phase <> 'done') THEN
        event_name := NEW.body->>'status';
        finished := (NEW.body->>'finished_at')::float8;
        IF event_name IN ('completed', 'failed') AND finished >= extract(epoch FROM now() - interval '24 hours') THEN
            INSERT INTO pm_recent_completions(id, pool, status, finished_at)
            VALUES (NEW.id, pool_name, event_name, finished) ON CONFLICT (id) DO NOTHING;
        END IF;
        -- Imported terminal jobs contribute to the window at their original finish time.
        IF TG_OP = 'INSERT' THEN RETURN NULL; END IF;
    END IF;
    IF pool_name IS NOT NULL AND event_name IN ('submitted', 'completed', 'failed') THEN
        INSERT INTO pm_pool_job_totals(pool, event, total) VALUES (pool_name, event_name, 1)
        ON CONFLICT (pool, event) DO UPDATE SET total = pm_pool_job_totals.total + 1;
    END IF;
    RETURN NULL;
END;
$$;
DROP TRIGGER IF EXISTS pm_pool_job_event ON pm_jobs;
CREATE TRIGGER pm_pool_job_event AFTER INSERT OR UPDATE OF phase ON pm_jobs
    FOR EACH ROW EXECUTE FUNCTION pm_count_pool_job_event();

ALTER TABLE pm_recent_completions ADD COLUMN IF NOT EXISTS monitor_code text;
CREATE TABLE IF NOT EXISTS pm_task_issue_totals (
    pool text NOT NULL, model text NOT NULL, code text NOT NULL, total bigint NOT NULL,
    PRIMARY KEY (pool, model, code)
);
CREATE TABLE IF NOT EXISTS pm_enhancer_attempt_error_totals (
    pool text NOT NULL, model text NOT NULL, code text NOT NULL, total bigint NOT NULL,
    PRIMARY KEY (pool, model, code)
);
CREATE TABLE IF NOT EXISTS pm_enhancer_fallback_totals (
    pool text NOT NULL, from_model text NOT NULL, to_model text NOT NULL,
    result text NOT NULL, total bigint NOT NULL,
    PRIMARY KEY (pool, from_model, to_model, result)
);
"""

# Keep old lifecycle triggers intact during a rolling upgrade. PostgreSQL runs
# pm_terminal_issue after pm_pool_job_event in the same committing transaction.
SCHEMA += f"""
CREATE OR REPLACE FUNCTION pm_count_terminal_issue() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    detail jsonb := NEW.body #> '{{request_metadata,monitoring}}';
    issue_code text := coalesce(detail->>'code', 'E9999');
    issue_model text := 'none';
BEGIN
    IF issue_code IN {(*ENHANCER_ERRORS, NSFW)} THEN
        issue_model := coalesce(nullif(detail->>'model', ''), 'unknown');
    ELSIF issue_code NOT IN {tuple(ERROR_STAGES)} THEN
        issue_code := 'E9999';
    END IF;
    UPDATE pm_recent_completions SET monitor_code=issue_code WHERE id=NEW.id;
    INSERT INTO pm_task_issue_totals(pool, model, code, total)
    VALUES (coalesce(NEW.body->>'workflow_name', 'unknown'), issue_model, issue_code, 1)
    ON CONFLICT (pool, model, code) DO UPDATE SET total = pm_task_issue_totals.total + 1;
    RETURN NULL;
END;
$$;
DROP TRIGGER IF EXISTS pm_terminal_issue ON pm_jobs;
CREATE TRIGGER pm_terminal_issue AFTER UPDATE OF phase ON pm_jobs
    FOR EACH ROW WHEN (OLD.phase <> 'done' AND NEW.phase = 'done' AND NEW.body->>'status' = 'failed')
    EXECUTE FUNCTION pm_count_terminal_issue();
"""


MAINTENANCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS pm_schema_version (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    version integer NOT NULL
);
CREATE TABLE IF NOT EXISTS pm_maintenance (
    kind text PRIMARY KEY,
    next_run timestamptz NOT NULL DEFAULT '-infinity',
    last_success timestamptz,
    duration_s double precision NOT NULL DEFAULT 0,
    runs bigint NOT NULL DEFAULT 0,
    removed bigint NOT NULL DEFAULT 0,
    failures bigint NOT NULL DEFAULT 0,
    lock_timeouts bigint NOT NULL DEFAULT 0
);
INSERT INTO pm_maintenance(kind) VALUES ('jobs'), ('orphans'), ('archives')
ON CONFLICT DO NOTHING;
"""

# Inspect pm_jobs through the catalogs. A SELECT against the table itself
# would queue behind pending DDL.
_COLUMNS = {
    "pm_jobs": "id recipe body created expires phase refs token lease attempt backend accepted submissions takeovers enhancer_token pool",
    "pm_nodes": "backend recipe seen detail",
    "pm_job_totals": "event total",
    "pm_prompt_rewrite_totals": "pool result total",
    "pm_prompt_enhancer_attempt_totals": "pool model result total",
    "pm_pool_job_totals": "pool event total",
    "pm_recent_completions": "id pool status finished_at monitor_code",
    "pm_task_issue_totals": "pool model code total",
    "pm_enhancer_attempt_error_totals": "pool model code total",
    "pm_enhancer_fallback_totals": "pool from_model to_model result total",
}
_INDEXES = {
    "pm_schedule_pool", "pm_expiry", "pm_upload_refs",
    "pm_recent_completions_id", "pm_recent_completions_time",
}
_FUNCTIONS = {
    name: body.strip() for name, body in re.findall(
        r"CREATE OR REPLACE FUNCTION (\w+)\(\).*?AS \$\$(.*?)\$\$;", SCHEMA, re.DOTALL
    )
}
_TRIGGERS = {
    "pm_job_event": "pm_count_job_event",
    "pm_prompt_rewrite": "pm_count_prompt_rewrite",
    "pm_pool_job_event": "pm_count_pool_job_event",
    "pm_terminal_issue": "pm_count_terminal_issue",
}


def _state(conn):
    tables = {
        row["relname"]: set(row["columns"])
        for row in conn.execute("""
            SELECT c.relname, array_agg(a.attname) AS columns
            FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            JOIN pg_attribute a ON a.attrelid=c.oid
            WHERE n.nspname=current_schema() AND c.relkind='r' AND starts_with(c.relname,'pm_')
              AND a.attnum>0 AND NOT a.attisdropped GROUP BY c.relname""")
    }
    version = 0
    if "pm_schema_version" in tables:
        row = conn.execute("SELECT version FROM pm_schema_version WHERE singleton").fetchone()
        version = row["version"] if row else 0
        if version > VERSION:
            raise RuntimeError(f"unsupported database schema version {version}")
    registered = version == VERSION and "pm_maintenance" in tables
    if any(not set(cols.split()) <= tables.get(name, set()) for name, cols in _COLUMNS.items()):
        return False, registered

    indexes = {r["relname"] for r in conn.execute("""
        SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
        JOIN pg_index i ON i.indexrelid=c.oid
        WHERE n.nspname=current_schema() AND i.indisvalid AND starts_with(c.relname,'pm_')""")}
    triggers = {
        r["tgname"]: (r["proname"], r["prosrc"].strip())
        for r in conn.execute("""
            SELECT t.tgname, p.proname, p.prosrc FROM pg_trigger t
            JOIN pg_proc p ON p.oid=t.tgfoid JOIN pg_class c ON c.oid=t.tgrelid
            JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname=current_schema() AND c.relname='pm_jobs'
              AND t.tgenabled IN ('O','A') AND NOT t.tgisinternal""")
    }
    compatible = _INDEXES <= indexes and all(
        triggers.get(name) == (fn, _FUNCTIONS[fn])
        for name, fn in _TRIGGERS.items()
    )
    return compatible, registered


def _migrate(conn) -> bool | None:
    """Return whether queue DDL ran, or None if the schema was already current."""
    conn.execute("""SET LOCAL lock_timeout='2s'; SET LOCAL statement_timeout='60s';
                    SET LOCAL idle_in_transaction_session_timeout='30s'""")
    if _state(conn) == (True, True):
        return
    conn.execute("SELECT pg_advisory_xact_lock(65001401)")
    compatible, registered = _state(conn)
    if compatible and registered:
        return
    if not compatible:
        conn.execute(SCHEMA)
        if not _state(conn)[0]:
            raise RuntimeError("database schema is still incomplete after migration")
    conn.execute(MAINTENANCE_SCHEMA)
    # Legacy unpooled executors advertised no pool in their heartbeat.
    conn.execute("""UPDATE pm_jobs j SET pool='' FROM pm_nodes n
        WHERE j.pool IS NULL AND j.recipe=n.recipe AND coalesce(n.detail->>'pool','')=''
        AND j.phase IN ('prepare','ready','execute')""")
    conn.execute("""INSERT INTO pm_schema_version(version) VALUES (%s)
                    ON CONFLICT (singleton) DO UPDATE SET version=excluded.version""", (VERSION,))
    return not compatible


def migrate(db):
    for delay in (2, 4, 8, None):
        try:
            with db() as conn:
                queue_ddl = _migrate(conn)
            if queue_ddl is not None:
                logger.info("Installed queue schema version=%s queue_ddl=%s", VERSION, queue_ddl)
            return
        except LockNotAvailable:
            if delay is None:
                raise
            logger.warning("Schema lock timeout, retrying in %ss", delay)
            time.sleep(delay)
