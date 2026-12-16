"""A role must start with only its own Python package and the shared code."""

from pathlib import Path
import subprocess
import sys
import textwrap


def run_isolated(source):
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_service_without_executor_or_torch():
    run_isolated("""
        import sys
        import tempfile

        sys.modules["phanmovie_executor"] = None
        sys.modules["torch"] = None
        from app.config import Settings
        from phanmovie_service import main, service, web

        with tempfile.TemporaryDirectory() as output:
            app = web.create_app(Settings(output_dir=output))
            assert app.test_client().get("/api/v3/contents/generations/config").status_code == 200
    """)


def test_executor_without_service():
    run_isolated("""
        import sys

        sys.modules["phanmovie_service"] = None
        from phanmovie_executor import executor, gunicorn_config, gunicorn_worker
        from phanmovie_executor.worker import resident
    """)
