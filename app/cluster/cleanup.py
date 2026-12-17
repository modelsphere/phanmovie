"""Cluster-wide retention. Never use a pooled connection for session locks."""

from contextlib import ExitStack, contextmanager
import logging
from pathlib import Path
import shutil
import time

import psycopg
from psycopg.rows import dict_row

from app.cluster.access_log import maintain_access_log
from app.cluster.request_archive import clean_request_archives, preserve_before_expiry
from app.jobs import Job, _JOB_ID_RE


logger = logging.getLogger(__name__)
BATCH = 100


@contextmanager
def job_registration(store, refs, *, allow_missing=False):
    """Provide a connection for one job INSERT, fencing concurrent upload deletion."""
    if not refs or allow_missing:
        # Legacy imports may lack the files. They only need to fence the INSERT.
        with store.db(timeout=30) as conn:
            if refs:
                conn.execute("SELECT pg_advisory_xact_lock_shared(65001402)")
            yield conn
        return

    # A cleaner can unlink between stat and INSERT. Protect both on one dedicated
    # session, but keep the potentially slow filesystem check outside a transaction.
    # Closing this session releases the lock even on a failed check or INSERT.
    with psycopg.connect(
        store.dsn, autocommit=True, connect_timeout=5, application_name="phanmovie-upload",
    ) as conn:
        conn.execute("SET lock_timeout='5s'; SET statement_timeout='15s'")
        conn.execute("SELECT pg_advisory_lock_shared(65001402)")
        if any(not Path(ref).is_file() for ref in refs):
            raise ValueError("uploaded input no longer exists")
        yield conn


def _remove_job_files(conn, store, row):
    root = store.root
    job_id = row["id"]
    if not _JOB_ID_RE.fullmatch(job_id):
        raise ValueError("invalid task ID")
    job = Job(**row["body"])
    if job.id != job_id:
        raise ValueError("task ID differs from stored document")
    job.output_dir = str(root)
    conn.execute("SELECT 1")
    if store.archive_requests:
        preserve_before_expiry(job)
    for parent, name in [
        (root, job_id + s) for s in (".mp4", ".json", ".cli.log")
    ] + [
        (root / "_scratch", job_id),
        (root / "_prompts", job_id + ".json"),
    ]:
        if parent.is_symlink():
            continue
        target = parent / name
        try:
            target.lstat()
        except FileNotFoundError:
            continue
        # A slow filesystem call may outlive our session. Never reconnect in-place.
        directory = not target.is_symlink() and target.is_dir()
        conn.execute("SELECT 1")
        if directory:
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)


def _unlink_upload(conn, path):
    if path.is_symlink() or not path.is_file():
        return False
    # Only this single unlink excludes a concurrent reference registration.
    # Keep the shared lock against legacy cleaners when we release exclusive.
    if not conn.execute("SELECT pg_try_advisory_lock(65001402) AS ok").fetchone()["ok"]:
        return False
    try:
        if conn.execute(
            "SELECT 1 FROM pm_jobs WHERE refs @> ARRAY[%s] LIMIT 1", (str(path),)
        ).fetchone():
            return False
        path.unlink(missing_ok=True)
        return True
    finally:
        conn.execute("SELECT pg_advisory_unlock(65001402)")


def _jobs(conn, store, deleted_id=None):
    if deleted_id is None:
        conn.execute("""DELETE FROM pm_recent_completions
            WHERE finished_at < extract(epoch FROM now() - interval '24 hours')""")
        conn.execute("""UPDATE pm_jobs SET phase='purge',token=NULL,lease=NULL WHERE
            id IN (SELECT id FROM pm_jobs WHERE expires < extract(epoch from now())
            AND (phase='done' OR (phase IN ('ready','prepare') AND body->>'stage' IS NULL
            AND token IS NULL)) ORDER BY expires,id LIMIT %s FOR UPDATE SKIP LOCKED)""", (BATCH,))
    rows = conn.execute(
        """SELECT id,refs,body FROM pm_jobs WHERE phase='purge'
           AND (%s::text IS NULL OR id=%s) ORDER BY created,id LIMIT %s""",
        (deleted_id, deleted_id, BATCH),
    ).fetchall()
    removed = failures = 0
    uploads = set()
    for row in rows:
        try:
            _remove_job_files(conn, store, row)
        except (OSError, ValueError, TypeError, KeyError):
            failures += 1
            logger.exception("Retaining purge record for retry job=%s", row["id"])
            continue
        removed += conn.execute(
            "DELETE FROM pm_jobs WHERE id=%s AND phase='purge'", (row["id"],)
        ).rowcount
        uploads.update(row["refs"])

    directory = store.root / "_uploads"
    for path in map(Path, uploads):
        if path.parent == directory and not directory.is_symlink():
            try:
                _unlink_upload(conn, path)
            except OSError:
                failures += 1
                logger.exception("Will retry upload removal during orphan sweep")
    return removed, failures


def _candidates(directory, cutoff, *, scratch):
    if directory.is_symlink() or not directory.is_dir():
        return
    batch = []
    for item in directory.iterdir():
        if scratch and not _JOB_ID_RE.fullmatch(item.name):
            continue
        try:
            if item.is_symlink() or item.lstat().st_mtime >= cutoff:
                continue
            if scratch and not item.is_dir():
                continue
        except FileNotFoundError:
            continue
        batch.append(item)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def _orphans(conn, store):
    cutoff = time.time() - store.retention
    removed = 0
    for batch in _candidates(store.root / "_scratch", cutoff, scratch=True):
        live = {r["id"] for r in conn.execute(
            "SELECT id FROM pm_jobs WHERE id = ANY(%s)", ([p.name for p in batch],)
        )}
        for path in batch:
            if path.name not in live:
                conn.execute("SELECT 1")
                shutil.rmtree(path)
                removed += 1
    for batch in _candidates(store.root / "_uploads", cutoff, scratch=False):
        # Avoid even trying the exclusive lock on referenced files. Recheck
        # against a fresh snapshot inside _unlink_upload for each candidate.
        unused = conn.execute("""
            SELECT path FROM unnest(%s::text[]) AS p(path)
            WHERE NOT EXISTS (SELECT 1 FROM pm_jobs WHERE refs @> ARRAY[p.path])""",
            ([str(p) for p in batch],),
        ).fetchall()
        for row in unused:
            removed += _unlink_upload(conn, Path(row["path"]))
    return removed, 0


def _due(conn):
    return {r["kind"] for r in conn.execute(
        "SELECT kind FROM pm_maintenance WHERE next_run <= now()"
    )}


def _run_phase(conn, store, kind, interval):
    start = time.monotonic()
    removed = failures = timeouts = 0
    try:
        if kind == "jobs":
            removed, failures = _jobs(conn, store)
            if removed == BATCH:
                interval = 0  # Drain full batches without waiting five minutes.
        elif kind == "orphans":
            removed, failures = _orphans(conn, store)
        else:
            removed = clean_request_archives(store.root, check_session=lambda: conn.execute("SELECT 1"))
            conn.execute("SELECT 1")
            maintain_access_log(store.root)
    except (OSError, psycopg.errors.LockNotAvailable, psycopg.errors.QueryCanceled) as exc:
        failures += 1
        timeouts = int(isinstance(exc, psycopg.errors.LockNotAvailable))
        logger.exception("Cleanup phase failed kind=%s", kind)
    duration = time.monotonic() - start
    if failures:
        interval = min(interval, store.reaper_interval)
    conn.execute("""
        UPDATE pm_maintenance SET next_run=now()+%s * interval '1 second',
            last_success=CASE WHEN %s THEN now() ELSE last_success END,
            duration_s=%s, runs=runs+1, removed=removed+%s,
            failures=failures+%s, lock_timeouts=lock_timeouts+%s WHERE kind=%s""",
        (interval, not failures, duration, removed, failures, timeouts, kind),
    )
    logger.info("Cleanup kind=%s removed=%d failures=%d duration_s=%.3f",
                kind, removed, failures, duration)
    return removed


def _acquire_session(store, stack):
    conn = stack.enter_context(psycopg.connect(
        store.dsn, autocommit=True, row_factory=dict_row,
        connect_timeout=5, application_name="phanmovie-cleanup",
    ))
    conn.execute("""SET lock_timeout='1s'; SET statement_timeout='10s';
                    SET idle_in_transaction_session_timeout='30s'""")
    if not conn.execute("SELECT pg_try_advisory_lock(65001403) AS ok").fetchone()["ok"]:
        return None
    # Legacy cleaners take this key exclusively for both mark and purge.
    if not conn.execute("SELECT pg_try_advisory_lock_shared(65001402) AS ok").fetchone()["ok"]:
        return None
    return conn


def run(store, deleted_id=None, *, scheduled=False):
    with ExitStack() as stack:
        if scheduled:
            # Filter simultaneous checks, then release the row and pool slot
            # before connecting. The session lock and _due() decide who runs.
            with store.db() as pooled:
                pooled.execute("""SET LOCAL lock_timeout='1s'; SET LOCAL statement_timeout='10s';
                                  SET LOCAL idle_in_transaction_session_timeout='30s'""")
                if not pooled.execute("""
                    SELECT 1 FROM pm_maintenance WHERE kind='jobs'
                    AND EXISTS (SELECT 1 FROM pm_maintenance WHERE next_run<=now())
                    FOR UPDATE SKIP LOCKED""").fetchone():
                    return 0
        conn = _acquire_session(store, stack)
        if conn is None:
            return 0
        if deleted_id is not None:
            return _jobs(conn, store, deleted_id)[0]

        due = _due(conn)
        removed = 0
        for kind, interval in (("jobs", store.reaper_interval), ("orphans", 3600), ("archives", 86400)):
            if kind in due or not scheduled:
                conn.execute("SELECT 1")
                count = _run_phase(conn, store, kind, interval)
                if kind == "jobs":
                    removed = count
        return removed
