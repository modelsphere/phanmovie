import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


@pytest.mark.parametrize("failed_role", [None, "schedule"])
def test_service_manages_all_three_roles(tmp_path, failed_role):
    root = Path(__file__).resolve().parents[1]
    # Use the real entrypoint. Stand-ins record which roles it would start and stop.
    python = tmp_path / "python"
    python.write_text(f"#!{sys.executable}\n" + """
import os, signal, sys
from pathlib import Path
if sys.argv[2] == "phanmovie_service.runtime":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
role = "api" if sys.argv[2] == "gunicorn" else sys.argv[3]
def stop(*_):
    Path(role + ".stopped").touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
with open(role + ".pid", "a") as f:
    print(os.getpid(), file=f)
Path(role + ".ready").touch()
while True:
    signal.pause()
""")
    python.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", PYTHONPATH=str(root))
    roles = {"api", "prepare", "schedule"}
    service = subprocess.Popen([root / "phanmovie_service/entrypoint.sh"], cwd=tmp_path, env=env)
    try:
        deadline = time.monotonic() + 10
        while {p.stem for p in tmp_path.glob("*.ready")} != roles:
            assert service.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        if failed_role:
            os.kill(int((tmp_path / f"{failed_role}.pid").read_text()), signal.SIGKILL)
        else:
            service.terminate()
        assert service.wait(timeout=10) == (1 if failed_role else 0)
        assert {p.stem for p in tmp_path.glob("*.stopped")} == roles - {failed_role}
        assert all(len(p.read_text().splitlines()) == 1 for p in tmp_path.glob("*.pid"))
    finally:
        if service.poll() is None:
            service.terminate()
            service.wait(timeout=10)
