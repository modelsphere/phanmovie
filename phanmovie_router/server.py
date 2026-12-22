"""Stateless HTTP entry point for the four independently deployed workflow pools."""

import itertools
import json
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO

import httpx
from flask import Flask, Response, request
from werkzeug.exceptions import RequestEntityTooLarge

from .protocol import (
    DEFAULT_REFERENCE_WORKFLOW,
    REFERENCE_WORKFLOWS,
    TASKS,
    WORKFLOWS,
    media_payload,
    v3_workflow,
)
from .protocol.env import load_env
from .protocol.errors import error_response

_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _hop_headers(headers):
    return _HOP | {name.strip().lower() for name in headers.get("connection", "").split(",")}


@dataclass(frozen=True)
class RouterSettings:
    reference_workflow: str = DEFAULT_REFERENCE_WORKFLOW


class Pool:
    def __init__(self, urls):
        self.urls = tuple(dict.fromkeys(urls))
        self.turn = itertools.count()

    def candidates(self):
        if self.urls:
            first = next(self.turn) % len(self.urls)
            yield from self.urls[first:]
            yield from self.urls[:first]


def create_app(mapping=None, *, client=None, settings=None):
    env = load_env()
    if settings is None:
        settings = RouterSettings(
            reference_workflow=env.get("PHANMOVIE_REFERENCE_WORKFLOW", DEFAULT_REFERENCE_WORKFLOW),
        )
    if settings.reference_workflow not in REFERENCE_WORKFLOWS:
        raise ValueError("PHANMOVIE_REFERENCE_WORKFLOW must be dfr_msr or msr_two_stages")
    if mapping is None:
        mapping = json.loads(env["PHANMOVIE_ROUTER_POOLS"])
    if not isinstance(mapping, dict) or not mapping or mapping.keys() - WORKFLOWS:
        raise ValueError("PHANMOVIE_ROUTER_POOLS must map workflow names to API URLs")
    pools = {}
    for name, urls in mapping.items():
        if not isinstance(urls, list) or not urls:
            raise ValueError(f"{name} requires at least one API URL")
        origins = []
        for value in urls:
            url = httpx.URL(value)
            if (
                url.scheme not in ("http", "https")
                or not url.host
                or url.path != "/"
                or url.query
                or url.fragment
                or url.userinfo
            ):
                raise ValueError(f"{name} requires HTTP(S) origins")
            origins.append(str(url).rstrip("/"))
        pools[name] = Pool(origins)
    shared = Pool(url for pool in pools.values() for url in pool.urls)
    client = client or httpx.Client(
        trust_env=False, follow_redirects=False, timeout=httpx.Timeout(None, connect=5, write=60, pool=10)
    )
    app = Flask("phanmovie-router", static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error_response("upload too large (limit 32 MB)", code="payload_too_large", status=413)

    @app.route(
        "/", defaults={"path": ""}, methods=["GET", "POST", "DELETE", "PUT", "PATCH", "OPTIONS", "HEAD"]
    )
    @app.route("/<path:path>", methods=["GET", "POST", "DELETE", "PUT", "PATCH", "OPTIONS", "HEAD"])
    def proxy(path):
        prefix = request.headers.get("X-Forwarded-Prefix", "").split(",")[-1].strip().rstrip("/")
        route = "/" + path
        if prefix and route.startswith(prefix + "/"):
            route = route[len(prefix) :]
        if route == "/v1" or route.startswith("/v1/"):
            return error_response("not found", code="not_found", status=404)
        pool = shared
        body = request.get_data()
        if request.method == "POST" and route == TASKS:
            # Malformed requests still get the public API's usual validation envelope.
            data = request.get_json(silent=True)
            if isinstance(data, dict):
                try:
                    media_payload(data.get("background_image"), "background_image")
                    content = data.get("content")
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") in ("image_url", "audio_url"):
                                field = block["type"]
                                media_payload(block.get(field), field)
                except ValueError as exc:
                    return failure(route, 400, str(exc))
                try:
                    workflow = v3_workflow(data, settings)
                except ValueError:
                    workflow = None
                if isinstance(workflow, str) and workflow in WORKFLOWS:
                    pool = pools.get(workflow)
                    if pool is None:
                        return failure(route, 503, "workflow pool is not configured")
        exclude = _hop_headers(request.headers) | {"host", "content-length"}
        headers = {k: v for k, v in request.headers if k.lower() not in exclude}
        headers.setdefault("Accept-Encoding", "identity")
        headers.setdefault("X-Forwarded-Host", request.host)
        headers.setdefault("X-Forwarded-Proto", request.scheme)
        headers["X-Forwarded-For"] = ", ".join(
            filter(None, (request.headers.get("X-Forwarded-For"), request.remote_addr))
        )
        target = request.environ.get("RAW_URI") or request.environ.get("REQUEST_URI")
        if not target or not target.startswith("/"):
            target = request.full_path.rstrip("?")
        for origin in pool.candidates():
            try:
                # HTTPX retains the request on its response. Close the upload buffer
                # after sending, and start from byte zero on a connection retry.
                with (BytesIO(body) if body else nullcontext(body)) as payload:
                    upstream = client.build_request(request.method, origin + target, headers=headers, content=payload)
                    result = client.send(upstream, stream=True)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
            except httpx.RequestError:
                return failure(route, 502, "upstream communication failed")
            excluded = _hop_headers(result.headers)
            response = Response(
                result.iter_raw(),
                status=result.status_code,
                headers=[(k, v) for k, v in result.headers.multi_items() if k.lower() not in excluded],
            )
            response.call_on_close(result.close)
            return response
        return failure(route, 503, "no reachable backend in the selected pool")

    return app


def failure(route, status, message):
    if route == TASKS:
        return {"error": message}, status
    return error_response(message, type_="server_error", code="backend_unavailable", status=status)
