"""Asynchronous access log for one Gunicorn worker in a pool Pod."""

import atexit
from datetime import UTC, datetime
import fcntl
from itertools import groupby
import logging
from pathlib import Path
from queue import Empty, Full, Queue
import tempfile
from threading import Lock, Thread
from time import monotonic

from app.cluster.access_log import LOG_NAME, SHARD_DIR

logger = logging.getLogger("app.access")


def _append_records(path: Path, lines) -> None:
    with path.open("a+b") as output:
        # A killed writer or a full volume can leave an incomplete last line.
        # The collector only checkpoints complete lines. Repair the tail before
        # appending so the next request cannot become part of the damaged line.
        end = output.tell()
        if end:
            output.seek(end - 1)
            if output.read(1) != b"\n":
                while end:
                    start = max(0, end - 8192)
                    output.seek(start)
                    index = output.read(end - start).rfind(b"\n")
                    if index >= 0:
                        end = start + index + 1
                        break
                    end = start
                output.truncate(end)
        output.write("".join(lines).encode("utf-8", errors="backslashreplace"))


class PodLogWriter:
    def __init__(self, root: Path, pod: str, uid: str):
        if not all(value and Path(value).name == value and value not in {".", ".."}
                   for value in (pod, uid)):
            raise ValueError("invalid access log Pod name or UID")
        self.directory = root / SHARD_DIR / f"{pod}_{uid}"
        self.lock_path = Path(tempfile.gettempdir()) / f"phanmovie-access-{uid}.lock"
        self.queue = Queue(maxsize=4096)
        self._admission = Lock()
        self._closed = False
        self.thread = None

    def write(self, line: str) -> None:
        now = datetime.now(UTC)
        stamp = now.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        # The spool is newline framed, including fields supplied by a client.
        line = line.replace("\r", r"\r").replace("\n", r"\n")
        record = f"{stamp} {line}\n"
        with self._admission:
            if not self._closed:
                # Gunicorn can preload the application in its master. Start the
                # thread in the process that actually handles the first request.
                if self.thread is None:
                    self.thread = Thread(target=self._run, name="access-log-writer", daemon=True)
                    self.thread.start()
                    atexit.register(self.close)
                try:
                    self.queue.put_nowait(record)
                    return
                except Full:
                    pass
        logger.warning("access log fallback: %s", record.rstrip("\n"))

    def close(self):
        with self._admission:
            if self._closed:
                return
            self._closed = True
        if self.thread is not None:
            self.queue.put(None)
            self.thread.join()
            atexit.unregister(self.close)

    def _run(self):
        while (first := self.queue.get()) is not None:
            batch = [first]
            deadline = monotonic() + 0.1
            stopping = False
            while len(batch) < 128:
                try:
                    record = self.queue.get(timeout=max(0, deadline - monotonic()))
                except Empty:
                    break
                if record is None:
                    stopping = True
                    break
                batch.append(record)
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                with self.lock_path.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    for day, records in groupby(batch, key=lambda row: row[:10]):
                        _append_records(self.directory / f"{LOG_NAME}.{day}", records)
            except OSError:
                logger.exception("Failed to write Pod access log in %s", self.directory)
                for record in batch:
                    logger.warning("access log fallback: %s", record.rstrip("\n"))
            if stopping:
                return
