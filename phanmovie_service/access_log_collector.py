"""Collect complete Pod access-log lines into the existing daily UTC logs."""

from collections import defaultdict
from contextlib import contextmanager
from datetime import date, timedelta
import errno
import fcntl
import json
import logging
import os
from pathlib import Path
import signal
import stat
from threading import Event
from time import monotonic

from app.cluster import access_log

logger = logging.getLogger(__name__)
CHUNK_SIZE = 256 * 1024
BATCH_BYTES = 4 * 1024 * 1024


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save(path, state):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as output:
        json.dump(state, output, separators=(",", ":"))
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)
    _sync_directory(path.parent)


def _read_lines(path, offset):
    with path.open("rb") as source:
        source.seek(offset)
        data = source.read(CHUNK_SIZE)
        if len(data) == CHUNK_SIZE and b"\n" not in data:
            data += source.readline()
    return data[:data.rfind(b"\n") + 1]


@contextmanager
def collector_lock(root):
    with (root / ".access-collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Collector:
    """One owner per output PVC. A pending batch is recovered before rotation."""

    def __init__(self, root: Path):
        self.root = root
        self.shards = root / access_log.SHARD_DIR
        self.checkpoint = root / ".access-collector.json"
        self.last_maintenance = None
        self.next_full_scan = 0
        try:
            state = json.loads(self.checkpoint.read_bytes())
        except FileNotFoundError:
            state = {"offsets": {}}
        self.offsets = state["offsets"]
        if "pending" in state:
            for name, size in state["pending"].items():
                path = root / name
                if not path.exists() and size == 0:
                    continue
                with path.open("r+b") as output:
                    if os.fstat(output.fileno()).st_size < size:
                        raise OSError(f"aggregate shorter than its checkpoint: {name}")
                    output.truncate(size)
                    os.fsync(output.fileno())
            _save(self.checkpoint, {"offsets": self.offsets})

    def _collect_batch(self, payloads, offsets):
        # Save all destination lengths before touching any file. The single
        # checkpoint replacement commits the corresponding source offsets.
        sizes = {}
        for name in payloads:
            try:
                sizes[name] = (self.root / name).stat().st_size
            except FileNotFoundError:
                sizes[name] = 0
        _save(self.checkpoint, {"offsets": self.offsets, "pending": sizes})
        for name, data in payloads.items():
            with (self.root / name).open("ab") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
        _sync_directory(self.root)
        _save(self.checkpoint, {"offsets": offsets})
        self.offsets = offsets

    def _sources(self, today, full_scan):
        yesterday = today - timedelta(days=1)
        for directory in self.shards.glob("*"):
            if directory.is_symlink() or not directory.is_dir():
                continue
            if full_scan:
                sources = directory.glob("server.log.????-??-??")
            else:
                sources = (directory / f"server.log.{day}" for day in (today, yesterday))
            for source in sources:
                try:
                    info = source.lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(info.st_mode):
                    continue
                suffix = source.name.removeprefix("server.log.")
                try:
                    day = date.fromisoformat(suffix)
                except ValueError:
                    continue
                if day <= today and day.isoformat() == suffix:
                    yield source, day, info.st_size

    def sweep(self):
        now = access_log._utc_now()
        today = now.date()
        cutoff = today - timedelta(days=access_log.ARCHIVE_DAYS)
        if self.last_maintenance != today:
            access_log.maintain_access_log(self.root, instant=now)
            self.last_maintenance = today
            self.next_full_scan = 0
        full_scan = monotonic() >= self.next_full_scan
        if full_scan:
            self.next_full_scan = monotonic() + 60

        offsets = self.offsets.copy()
        payloads = defaultdict(bytearray)
        expired_targets = set()
        total = 0
        backlog = False
        for source, day, size in self._sources(today, full_scan):
            key = str(source.relative_to(self.shards))
            offset = offsets.get(key, 0)
            if size < offset:
                raise OSError(f"shard shorter than its checkpoint: {key}")
            if size == offset:
                if day < cutoff:
                    # The offset was committed in an earlier sweep.
                    source.unlink()
                    try:
                        source.parent.rmdir()
                    except OSError as exc:
                        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                            raise
                continue
            data = _read_lines(source, offset)
            if not data:
                continue  # An incomplete final line is still owned by its writer.
            target = access_log.LOG_NAME if day == today else source.name
            payloads[target].extend(data)
            if day < cutoff:
                expired_targets.add(target)
            offsets[key] = offset + len(data)
            if offsets[key] < size:
                backlog = True
                if day < today - timedelta(days=1):
                    self.next_full_scan = 0
            total += len(data)
            if total >= BATCH_BYTES:
                self._collect_batch(payloads, offsets)
                offsets = self.offsets.copy()
                payloads.clear()
                total = 0
        for key in self.offsets:
            if key.rsplit(".", 1)[-1] < cutoff.isoformat() and not (self.shards / key).exists():
                offsets.pop(key, None)
        if payloads:
            self._collect_batch(payloads, offsets)
        elif offsets != self.offsets:
            _save(self.checkpoint, {"offsets": offsets})
            self.offsets = offsets
        for name in expired_targets:
            (self.root / name).unlink(missing_ok=True)
        return backlog


def main():
    logging.basicConfig(level=logging.INFO)
    root = Path(os.environ["PHANMOVIE_OUTPUT_DIR"])
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    with collector_lock(root):
        collector = Collector(root)
        while not stop.is_set():
            if not collector.sweep():
                stop.wait(1)


if __name__ == "__main__":
    main()
