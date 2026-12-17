from collections import Counter
from datetime import UTC, datetime, timedelta
import fcntl
import multiprocessing
from threading import Event, current_thread
from unittest.mock import patch

import pytest
from werkzeug.test import Client

from app.cluster import access_log
from phanmovie_service.access_log import AccessLogMiddleware
from phanmovie_service import access_log_collector as collection
from phanmovie_service import access_log_writer as writer


REQUEST_TIME = datetime(2027, 2, 1, 12, tzinfo=UTC)


def _app(environ, start_response):
    start_response("200 OK", [])
    return []


def _write_requests(root, pod, worker):
    env = {"PHANMOVIE_ACCESS_LOG_POD_NAME": pod, "PHANMOVIE_ACCESS_LOG_POD_UID": pod}
    with patch.dict("os.environ", env), patch.object(writer, "datetime") as clock:
        clock.now.return_value = REQUEST_TIME
        app = AccessLogMiddleware(_app, str(root))
        client = Client(app)
        for i in range(32):
            client.get("/test?access_token=secret", headers={"X-Request-ID": f"{pod}-{worker}-{i}"})
        client.get("/health")
        app.writer.close()


def test_concurrent_pod_workers_drain_then_collect_once(tmp_path, monkeypatch):
    monkeypatch.setattr(access_log, "_utc_now", lambda: REQUEST_TIME)
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_write_requests, args=(tmp_path, pod, n))
               for pod in ("one", "two") for n in (1, 2)]
    for proc in workers:
        proc.start()
    for proc in workers:
        proc.join(20)
        assert proc.exitcode == 0
    assert not (tmp_path / ".server.log.lock").exists()
    assert not (tmp_path / "server.log").exists()
    collector = collection.Collector(tmp_path)
    collector.sweep()
    collection.Collector(tmp_path).sweep()
    source = [p for p in (tmp_path / "_access").glob("*/*")]
    lines = (tmp_path / "server.log").read_text().splitlines()
    assert len(source) == 2 and Counter(lines) == Counter(
        row for p in source for row in p.read_text().splitlines())
    assert len(lines) == 128 and len({line.split()[2] for line in lines}) == 128
    assert all("<redacted>" in line and "secret" not in line for line in lines)


def test_request_thread_never_locks_and_full_queue_falls_back(tmp_path, monkeypatch, caplog):
    entered, release = Event(), Event()
    flock = fcntl.flock

    def hold(fd, op):
        assert current_thread().name == "access-log-writer"
        entered.set()
        assert release.wait(15)
        return flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", hold)
    sink = writer.PodLogWriter(tmp_path, "pod", "uid")
    try:
        sink.write("first")
        assert entered.wait(5)
        for i in range(sink.queue.maxsize):
            sink.write(f"queued {i}")
        sink.write("overflow")
        assert "overflow" in caplog.text
    finally:
        release.set()
        sink.close()
    saved = [line for path in sink.directory.glob("server.log.*")
             for line in path.read_text().splitlines()]
    assert len(saved) == 4097 and all("overflow" not in line for line in saved)


def test_delayed_midnight_batch_legacy_rotation_and_retention(tmp_path):
    before = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    after = before + timedelta(seconds=1)
    sink = writer.PodLogWriter(tmp_path, "pod", "uid")
    with patch.object(writer, "datetime") as clock:
        clock.now.side_effect = [before, after]
        sink.write("old")
        sink.write("new")
    sink.close()
    with patch.object(access_log, "_utc_now", return_value=before):
        access_log.write_access_log(tmp_path, "legacy")
    collector = collection.Collector(tmp_path)
    with patch.object(access_log, "_utc_now", return_value=after):
        collector.sweep()
        archived = tmp_path / "server.log.2026-12-31"
        assert [r.split()[2] for r in archived.read_text().splitlines()] == ["legacy", "old"]
        old = sink.directory / archived.name
        with old.open("ab") as f:
            f.write(b"late\nunfinished")
        collector.sweep()
        assert archived.read_bytes().endswith(b"late\n")
        assert (tmp_path / "server.log").read_text().rstrip().endswith("new")
        writer._append_records(old, ["fixed\n"])
        collector.sweep()
        assert archived.read_bytes().endswith(b"late\nfixed\n")
    with patch.object(access_log, "_utc_now", return_value=before + timedelta(days=30)):
        collector.sweep()
        assert old.is_file() and archived.is_file()
    with patch.object(access_log, "_utc_now", return_value=before + timedelta(days=31)):
        collector.sweep()
        assert not old.exists() and not archived.exists()
        assert old.parent.is_dir()  # the following day's shard is still retained


@pytest.mark.parametrize("bytes_written", [0, 3, 8])
def test_recover_uncommitted_append_before_next_day_rotation(tmp_path, monkeypatch, bytes_written):
    now = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    monkeypatch.setattr(access_log, "_utc_now", lambda: now)
    shard = tmp_path / "_access" / "pod_uid" / "server.log.2026-12-31"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"first\n")
    collector = collection.Collector(tmp_path)
    collector.sweep()
    with shard.open("ab") as f:
        f.write(b"another\n")
    active = tmp_path / "server.log"
    save = collection._save

    def interrupted(path, state):
        if "pending" in state:
            save(path, state)
            with active.open("ab") as f:
                f.write(b"another\n"[:bytes_written])
            raise OSError("interrupted")

    with patch.object(collection, "_save", side_effect=interrupted):
        with pytest.raises(OSError, match="interrupted"):
            collector.sweep()
    now += timedelta(seconds=1)
    collection.Collector(tmp_path).sweep()
    assert (tmp_path / shard.name).read_bytes() == b"first\nanother\n"
    assert active.read_bytes() == b""


def test_collector_exclusive_per_volume(tmp_path):
    with collection.collector_lock(tmp_path):
        with pytest.raises(BlockingIOError), collection.collector_lock(tmp_path):
            pass
    with collection.collector_lock(tmp_path):
        collection.Collector(tmp_path).sweep()


def test_backfill_large_expired_shard_after_collector_outage(tmp_path, monkeypatch):
    now = datetime(2027, 2, 15, tzinfo=UTC)
    monkeypatch.setattr(access_log, "_utc_now", lambda: now)
    monkeypatch.setattr(collection, "CHUNK_SIZE", 16)
    monkeypatch.setattr(collection, "BATCH_BYTES", 20)
    collector = collection.Collector(tmp_path)
    for pod in ("pod_a", "pod_b"):
        shard = tmp_path / "_access" / pod / "server.log.2026-12-01"
        shard.parent.mkdir(parents=True)
        shard.write_bytes(b"record\n" * 10)
    for _ in range(10):
        if not collector.sweep():
            break
    assert set(collector.offsets.values()) == {70}
    assert not (tmp_path / "server.log.2026-12-01").exists()
    # Sweep expired, fully checkpointed sources on the next full scan.
    collector = collection.Collector(tmp_path)
    collector.sweep()
    assert not list((tmp_path / "_access").iterdir()) and not collector.offsets
