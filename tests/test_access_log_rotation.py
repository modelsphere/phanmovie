from datetime import UTC, datetime
import multiprocessing
import os
from unittest.mock import patch

from app.cluster import access_log
from phanmovie_service.access_log import AccessLogMiddleware


BEFORE_MIDNIGHT = datetime(2026, 12, 31, 23, 59, 59, 999000, UTC)
AFTER_MIDNIGHT = datetime(2027, 1, 1, tzinfo=UTC)


def _app(environ, start_response):
    start_response("200 OK", [])
    return []


def _request(middleware, request_id):
    environ = {"HTTP_X_REQUEST_ID": request_id, "REQUEST_METHOD": "GET", "PATH_INFO": "/queue"}
    middleware(environ, lambda status, headers, exc_info: None)


def _write_across_midnight(directory, worker, barrier):
    app = AccessLogMiddleware(_app, str(directory))
    for instant in (BEFORE_MIDNIGHT, AFTER_MIDNIGHT):
        with patch.object(access_log, "_utc_now", return_value=instant):
            barrier.wait(timeout=15)
            if worker == 0 and instant == AFTER_MIDNIGHT:
                access_log.maintain_access_log(directory)
            for i in range(10):
                _request(app, f"{worker}-{i}")


def test_concurrent_writers_rotate_once_at_utc_midnight(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    workers = [
        ctx.Process(target=_write_across_midnight, args=(tmp_path, i, barrier))
        for i in range(4)
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=25)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()

    expected_ids = sorted(f"{worker}-{i}" for worker in range(4) for i in range(10))
    for name, stamp in (
        ("server.log.2026-12-31", "2026-12-31 23:59:59,999"),
        ("server.log", "2027-01-01 00:00:00,000"),
    ):
        lines = (tmp_path / name).read_text().splitlines()
        assert all(line.startswith(stamp + " ") for line in lines)
        assert sorted(line.split()[2] for line in lines) == expected_ids


def test_upgrade_and_restart_preserve_existing_logs(tmp_path):
    active = tmp_path / "server.log"
    legacy = b"2026-12-30 first day\n2026-12-31 last day\n"
    active.write_bytes(legacy)
    os.utime(active, (BEFORE_MIDNIGHT.timestamp(), BEFORE_MIDNIGHT.timestamp()))
    with patch.object(access_log, "_utc_now", return_value=AFTER_MIDNIGHT):
        for request_id in ("first", "after-restart"):
            app = AccessLogMiddleware(_app, str(tmp_path))
            _request(app, request_id)
            access_log.maintain_access_log(tmp_path)
    assert (tmp_path / "server.log.2026-12-31").read_bytes() == legacy
    assert [line.split()[2] for line in active.read_text().splitlines()] == ["first", "after-restart"]


def test_restart_after_rename_completes_rotation(tmp_path):
    active = tmp_path / "server.log"
    archive = tmp_path / "server.log.2026-12-31"
    with patch.object(access_log, "_utc_now", return_value=BEFORE_MIDNIGHT):
        _request(AccessLogMiddleware(_app, str(tmp_path)), "before-restart")
    # The process exited after rename and before updating the active-day marker.
    active.rename(archive)
    with patch.object(access_log, "_utc_now", return_value=AFTER_MIDNIGHT):
        _request(AccessLogMiddleware(_app, str(tmp_path)), "after-restart")
    assert [line.split()[2] for line in archive.read_text().splitlines()] == ["before-restart"]
    assert [line.split()[2] for line in active.read_text().splitlines()] == ["after-restart"]


def test_idle_maintenance_rotates_and_keeps_30_full_utc_dates(tmp_path):
    boundary = tmp_path / "server.log.2026-12-01"
    expired = tmp_path / "server.log.2026-11-30"
    untouched = [
        tmp_path / "server.log.2026-11-30.gz", tmp_path / "server.log.2026-02-30",
        tmp_path / "server.log.20261130", tmp_path / "vid_example.cli.log",
    ]
    for path in [boundary, expired, *untouched]:
        path.write_text(path.name)
    directory = tmp_path / "server.log.2026-11-29"
    directory.mkdir()
    link = tmp_path / "server.log.2026-11-28"
    link.symlink_to(untouched[-1])
    with patch.object(access_log, "_utc_now", return_value=datetime(2026, 12, 30, tzinfo=UTC)):
        _request(AccessLogMiddleware(_app, str(tmp_path)), "last-request")
    with patch.object(access_log, "_utc_now", return_value=BEFORE_MIDNIGHT):
        access_log.maintain_access_log(tmp_path)
        access_log.maintain_access_log(tmp_path)
    assert "last-request" in (tmp_path / "server.log.2026-12-30").read_text()
    assert (tmp_path / "server.log").read_bytes() == b""
    assert boundary.is_file()
    assert not expired.exists()
    assert all(path.read_text() == path.name for path in untouched)
    assert link.is_symlink() and directory.is_dir()
    with patch.object(access_log, "_utc_now", return_value=AFTER_MIDNIGHT):
        access_log.maintain_access_log(tmp_path)
    assert not (tmp_path / "server.log.2026-12-31").exists()
    assert not boundary.exists()
