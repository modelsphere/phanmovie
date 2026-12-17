"""Run the three long-lived roles of one service replica."""

import logging
import os
import signal
import subprocess
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def main():
    entrypoint = Path(__file__).with_name("entrypoint.sh")
    grace = max(0, float(os.getenv("PHANMOVIE_DRAIN_SECONDS", "30"))) + 10
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    children = {}
    try:
        for role in ("prepare", "schedule", "api"):
            if stopping:
                return 0
            children[role] = subprocess.Popen([entrypoint, role], start_new_session=True)

        while not stopping:
            for role, process in children.items():
                status = process.poll()
                if status is not None:
                    logger.error("Service role %s exited unexpectedly (status %s)", role, status)
                    return 1
            time.sleep(0.2)
        return 0
    finally:
        # Each role has its own process group, including the Gunicorn workers.
        for process in children.values():
            signal_group(process, signal.SIGTERM)
        deadline = time.monotonic() + grace
        for process in children.values():
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                signal_group(process, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
