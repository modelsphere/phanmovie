"""Drain the worker's access log while its Pod is shutting down."""


def worker_exit(server, worker):
    app = getattr(worker, "wsgi", None)
    writer = getattr(getattr(app, "wsgi_app", None), "writer", None)
    if writer is not None:
        writer.close()
