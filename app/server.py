"""V3 task API with optional in-process GPU workers."""

from app.config import get_settings
from phanmovie_executor import supervisor
from phanmovie_service import web


def create_app(*, start_workers=True, job_store=None):
    settings = get_settings()
    app = web.create_app(settings, job_store=job_store)
    if start_workers:
        supervisor.init_supervisor(settings, app.extensions["job_store"])
    app.extensions["supervisor_fn"] = supervisor.get_supervisor
    app.extensions["local_health"] = lambda: supervisor._global_supervisor
    return app


def main() -> None:
    settings = get_settings()
    app = create_app(start_workers=True)
    try:
        # threaded=True so a long-running GET doesn't block; the heavy lifting is
        # already offloaded to worker subprocesses.
        app.run(host=settings.host, port=settings.port, threaded=True, use_reloader=False)
    finally:
        supervisor.shutdown_supervisor()


if __name__ == "__main__":
    main()
