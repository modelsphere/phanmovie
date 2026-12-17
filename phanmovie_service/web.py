"""Flask application and public workflow routes."""

from __future__ import annotations

import logging
import os
import sys
import time

from flask import Flask, jsonify
from werkzeug.middleware.proxy_fix import ProxyFix

from phanmovie_service.access_log import AccessLogMiddleware
from phanmovie_service.api.v3 import bp
from phanmovie_router.protocol.errors import error_response
from app.jobs import JobStore
from app.workflows import discover_workflows

logger = logging.getLogger(__name__)


class _StripForwardedPrefix:
    """Drop the proxy's mount prefix from PATH_INFO when it survives routing.

    Some gateways forward ``/some/prefix/api/v3/contents/generations/tasks`` unchanged and only tell us
    the mount point via ``X-Forwarded-Prefix``; others strip it themselves.
    ``ProxyFix`` turns that header into ``SCRIPT_NAME`` but leaves ``PATH_INFO``
    alone, so without this the app would 404 on every API call. Stripping the
    prefix here makes both gateway behaviours work.
    """

    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        script = environ.get("SCRIPT_NAME", "") or ""
        path = environ.get("PATH_INFO", "") or ""
        if script and path.startswith(script):
            environ["PATH_INFO"] = path[len(script):] or "/"
        return self.wsgi_app(environ, start_response)


def create_app(settings, *, job_store=None) -> Flask:
    logging.basicConfig(
        level=os.environ.get("PHANMOVIE_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    logger.info("boot: model_root=%s gpus=%s", settings.model_root, settings.gpu_ids)

    app = Flask(__name__, static_folder=None)
    app.config["JSON_AS_ASCII"] = False
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # cap JSON bodies

    # Behind the public reverse proxy: trust one hop of X-Forwarded-* so
    # scheme/host/prefix look right to url_for and friends. The dev server
    # itself reports absolute Location headers otherwise.
    proxy_hops = max(0, int(getattr(settings, "proxy_hops", 1)))
    if proxy_hops > 0:
        # innermost first: strip the prefix that ProxyFix is about to record,
        # then let ProxyFix set SCRIPT_NAME/wsgi.url_scheme/host.
        wsgi_app = _StripForwardedPrefix(app.wsgi_app)
        app.wsgi_app = ProxyFix(
            wsgi_app,
            x_for=proxy_hops,
            x_proto=proxy_hops,
            x_host=proxy_hops,
            x_port=proxy_hops,
            x_prefix=proxy_hops,
        )

    os.makedirs(settings.output_dir, exist_ok=True)
    os.makedirs(os.path.join(settings.output_dir, "_scratch"), exist_ok=True)

    # Per-request access log next to the outputs: the only way to tell "the
    # gateway answered 503" from "we answered 503" when the host has no public
    # IP and everything arrives through a proxy.
    app.wsgi_app = AccessLogMiddleware(app.wsgi_app, settings.output_dir)

    workflow_registry = discover_workflows()
    if not workflow_registry:
        raise RuntimeError("no workflows discovered under app.workflows")

    app.extensions["settings"] = settings
    app.extensions["job_store"] = job_store if job_store is not None else JobStore(
        retention_hours=settings.retention_hours, output_root=settings.output_dir,
        archive_requests=settings.archive_requests,
    )
    app.extensions["workflow_registry"] = workflow_registry
    app.extensions["started_at"] = time.time()

    app.register_blueprint(bp)

    @app.errorhandler(404)
    def _404(_):
        return jsonify({"error": {
            "message": "not found",
            "type": "invalid_request_error",
            "code": "not_found",
        }}), 404

    @app.errorhandler(413)
    def _413(_):
        limit_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return jsonify({"error": {
            "message": f"upload too large (limit {limit_mb} MB)",
            "type": "invalid_request_error",
            "code": "payload_too_large",
        }}), 413

    @app.errorhandler(Exception)
    def _unhandled(e: Exception):
        logger.exception("unhandled")
        return error_response(str(e), type_="server_error", code="internal", status=500)

    return app
