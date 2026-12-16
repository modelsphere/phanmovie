import os
import signal

worker_class = "phanmovie_executor.gunicorn_worker.GPUWorker"
graceful_timeout = int(os.environ.get("PHANMOVIE_DRAIN_SECONDS", "30")) + 10


def worker_exit(server, worker):
    app = getattr(worker, "wsgi", None)
    if app is not None:
        engine = app.extensions["engine"]
        engine.runner.shutdown_event.set()
        engine.runner.shutdown(grace=0)


def child_exit(server, worker):
    # Restart the container, including orphan CUDA children, if its sole WSGI
    # worker crashes. A fresh worker in the same namespace could double-book GPUs.
    if server.LISTENERS:
        os.kill(os.getpid(), signal.SIGTERM)
