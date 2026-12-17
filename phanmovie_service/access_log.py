"""Per-request access log.

When using a reverse proxy, an HTTP 503 can come from either side. This
middleware records requests in ``<output_dir>/server.log`` with a request id,
the forwarded-for chain, the status and the elapsed time. Fast, successful
health checks and metrics scrapes are omitted.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from time import monotonic
import uuid

from app.cluster.access_log import LOG_NAME, write_access_log
from phanmovie_service.access_log_writer import PodLogWriter

logger = logging.getLogger("app.access")

_PROBE_PATHS = frozenset({"/readyz", "/health", "/healthz", "/metrics"})
_SLOW_PROBE_MS = 1000


class AccessLogMiddleware:
    """Tag responses with a request id and record business and diagnostic traffic."""

    def __init__(self, wsgi_app, log_dir: str, *, enabled: bool = True) -> None:
        self.wsgi_app = wsgi_app
        self.enabled = enabled
        self.log_dir = Path(log_dir)
        self.writer = None
        if enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            if uid := os.environ.get("PHANMOVIE_ACCESS_LOG_POD_UID"):
                self.writer = PodLogWriter(self.log_dir, os.environ["PHANMOVIE_ACCESS_LOG_POD_NAME"], uid)

    def __call__(self, environ, start_response):
        if not self.enabled:
            return self.wsgi_app(environ, start_response)

        # Snapshot before ProxyFix runs: it rewrites environ in place, so by the
        # time the response comes back REMOTE_ADDR would be the forwarded value.
        client = environ.get("REMOTE_ADDR", "-")
        forwarded = environ.get("HTTP_X_FORWARDED_FOR", "")
        if forwarded:
            client = f"{client} <- {forwarded}"
        prefix = environ.get("HTTP_X_FORWARDED_PREFIX", "")
        path = environ.get("PATH_INFO", "-")
        if prefix and path.startswith(prefix):
            path = path[len(prefix):] or "/"
        if prefix:
            path = f"{prefix}{path}"

        request_id = environ.get("HTTP_X_REQUEST_ID") or uuid.uuid4().hex[:12]
        started = monotonic()
        response_status = "500 ?"
        content_length = ""

        def _start_response(status, headers, exc_info=None):
            nonlocal response_status, content_length
            headers = list(headers)
            response_status = status
            content_length = next((value for key, value in headers if key.lower() == "content-length"), "")
            headers.append(("X-Request-Id", request_id))
            return start_response(status, headers, exc_info)

        try:
            return self.wsgi_app(environ, _start_response)
        except BaseException:
            # The application can fail after calling start_response.
            response_status, content_length = "500 ?", ""
            raise
        finally:
            self._log(
                path=path,
                # After ProxyFix and prefix stripping, PATH_INFO is the route
                # the application saw. Keep the external path in the log line.
                route=environ.get("PATH_INFO", ""),
                query=environ.get("QUERY_STRING", ""),
                method=environ.get("REQUEST_METHOD", "-"),
                client=client,
                request_id=request_id,
                started=started,
                status=response_status,
                content_length=content_length,
            )

    # ---------- internals ----------

    def _log(self, *, path, route, query, method, client, request_id, started,
             status, content_length) -> None:
        duration_ms = (monotonic() - started) * 1000.0
        code = int(status[:3]) if status[:3].isdigit() else 0
        if (method in ("GET", "HEAD") and route in _PROBE_PATHS
                and 200 <= code < 300 and duration_ms < _SLOW_PROBE_MS):
            return
        # Never log the query for content URLs: it carries access_token.
        if query:
            path = f"{path}?{'<redacted>' if 'access_token' in query else query}"

        line = (
            f"{request_id} {client} {method} {path} "
            f"-> {status} {content_length + 'B' if content_length else '-'} "
            f"{duration_ms:.0f}ms"
        )
        try:
            if self.writer is None:
                write_access_log(self.log_dir, line)
            else:
                self.writer.write(line)
        except (OSError, UnicodeError):
            logger.exception("Failed to write %s", self.log_dir / LOG_NAME)
        if code >= 500:
            logger.warning("server-side %s", line)
