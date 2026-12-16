"""Daily UTC access logs shared by the API workers and maintenance processes."""

from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
import fcntl
import os
from pathlib import Path

#: Written next to the job outputs so it travels with the deployment.
LOG_NAME = "server.log"
SHARD_DIR = "_access"
ARCHIVE_DAYS = 30


def _utc_now() -> datetime:
    return datetime.now(UTC)


@contextmanager
def _current_log(directory: Path, instant=None):
    # All writers and rotators lock the same inode on the shared volume. Its
    # contents identify the active day even when a write straddles midnight.
    path = directory / LOG_NAME
    with (directory / ".server.log.lock").open("a+", encoding="ascii", errors="replace") as state:
        fcntl.flock(state, fcntl.LOCK_EX)
        now = instant or _utc_now()
        today = now.date()
        state.seek(0)
        marker = state.read()
        if marker != today.isoformat():
            try:
                previous = path.stat()
            except FileNotFoundError:
                previous = None
            try:
                active_day = date.fromisoformat(marker)
            except ValueError:
                # A legacy file, or an interrupted day-marker write.
                active_day = today
                if previous and previous.st_size:
                    active_day = datetime.fromtimestamp(previous.st_mtime, UTC).date()
            if previous and previous.st_size and active_day < today:
                path.rename(directory / f"{LOG_NAME}.{active_day}")
                previous = None
            if active_day <= today:
                if previous is None:
                    path.touch()
                state.seek(0)
                state.truncate()
                state.write(today.isoformat())
                state.flush()
        yield path, now


def write_access_log(directory: Path, line: str) -> None:
    with _current_log(directory) as (path, now), path.open("a", encoding="utf-8") as out:
        stamp = now.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        out.write(f"{stamp} {line}\n")


def maintain_access_log(directory: Path, *, instant=None) -> None:
    """Roll an idle log and expire archives by their UTC date."""
    if os.environ.get("PHANMOVIE_ACCESS_LOG_POD_UID"):
        # In sharded mode the volume's collector owns the aggregate files.
        return
    with _current_log(directory, instant) as (_, now):
        cutoff = now.date() - timedelta(days=ARCHIVE_DAYS)
    # Scan outside the writers' lock. Concurrent sweeps can delete the same
    # expired archive, but a writer only appends to the current file.
    with os.scandir(directory) as entries:
        for entry in entries:
            if not entry.name.startswith(LOG_NAME + "."):
                continue
            suffix = entry.name.removeprefix(LOG_NAME + ".")
            try:
                day = date.fromisoformat(suffix)
            except ValueError:
                continue
            if day.isoformat() == suffix and day < cutoff and entry.is_file(follow_symlinks=False):
                Path(entry.path).unlink(missing_ok=True)
