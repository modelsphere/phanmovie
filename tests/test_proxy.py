"""Tests for the reverse-proxy plumbing and the per-request access log.

Production has no public IP: everything arrives through a gateway. Two things
are covered here, both of which produced confusing HTTP 5xx in the console UI
before they were handled:

* the gateway may or may not strip its mount prefix before forwarding;
* a 5xx the browser sees may never have reached this process at all — the
  access log is what tells the two apart.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import pytest
from werkzeug.test import Client
from werkzeug.middleware.proxy_fix import ProxyFix

from phanmovie_service.access_log import AccessLogMiddleware
from phanmovie_service.web import _StripForwardedPrefix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TOKEN = "test-token"


@pytest.mark.parametrize("path,method,prefix,status,elapsed,logged", [
    ("/readyz", "GET", "", "200 OK", 0.999, False),
    ("/health", "HEAD", "", "204 No Content", 0, False),
    ("/video-demo/healthz?full=1", "GET", "/video-demo", "200 OK", 0, False),
    ("/metrics?format=text", "GET", "/video-demo", "200 OK", 0, False),
    ("/readyz", "GET", "", "200 OK", 1, True),
    ("/metrics", "HEAD", "", "200 OK", 1.25, True),
    ("/video-demo/readyz?full=1", "GET", "/video-demo", "503 Unavailable", 0, True),
    ("/health", "GET", "", "302 Found", 0, True),
    ("/metrics", "HEAD", "", "403 Forbidden", 0, True),
    ("/healthz", "POST", "", "200 OK", 0, True),
    ("/foo/readyz", "GET", "", "200 OK", 0, True),
    ("/metrics/", "GET", "", "200 OK", 0, True),
    ("/api/v3/contents/generations/tasks/vid_123", "GET", "", "200 OK", 0, True),
])
def test_probe_access_log_policy(tmp_path, path, method, prefix, status, elapsed, logged):
    def app(environ, start_response):
        start_response(status, [])
        return []

    proxied = ProxyFix(_StripForwardedPrefix(app), x_prefix=1)
    client = Client(AccessLogMiddleware(proxied, str(tmp_path)))
    headers = {"X-Request-Id": "probe-test", "X-Forwarded-Prefix": prefix}
    with patch("phanmovie_service.access_log.monotonic", side_effect=[0, elapsed]), \
         patch("phanmovie_service.access_log.write_access_log") as write:
        response = client.open(path, method=method, headers=headers)
    assert response.status == status
    assert response.headers["X-Request-Id"] == "probe-test"
    if logged:
        write.assert_called_once()
        assert f"{method} {path} -> {status}" in write.call_args.args[1]
    else:
        write.assert_not_called()


def test_probe_exception_after_start_response_is_logged(tmp_path):
    def app(environ, start_response):
        start_response("200 OK", [])
        raise RuntimeError("probe failed")

    client = Client(AccessLogMiddleware(app, str(tmp_path)))
    with patch("phanmovie_service.access_log.write_access_log") as write:
        with pytest.raises(RuntimeError, match="probe failed"):
            client.get("/readyz")
    write.assert_called_once()
    assert "GET /readyz -> 500" in write.call_args.args[1]


class ProxyAndAccessLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        os.environ["PHANMOVIE_OUTPUT_DIR"] = cls._tmp.name
        os.environ["PHANMOVIE_API_TOKEN"] = TOKEN
        from app.config import reset_settings_cache

        reset_settings_cache()
        from app.server import create_app

        cls.app = create_app(start_workers=False)
        cls.client = cls.app.test_client()
        cls.auth = {"Authorization": f"Bearer {TOKEN}"}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        for key in ("PHANMOVIE_OUTPUT_DIR", "PHANMOVIE_API_TOKEN"):
            os.environ.pop(key, None)
        from app.config import reset_settings_cache

        reset_settings_cache()

    def _log(self) -> str:
        path = os.path.join(self._tmp.name, "server.log")
        if not os.path.isfile(path):
            return ""
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def test_access_log_records_request_and_adds_request_id(self):
        resp = self.client.get("/api/v3/contents/generations/config", headers=self.auth)
        self.assertEqual(resp.status_code, 200)
        self.assertIn("X-Request-Id", resp.headers)
        log = self._log()
        self.assertIn("GET /api/v3/contents/generations/config -> 200", log)

    def test_client_supplied_request_id_is_echoed(self):
        resp = self.client.get("/api/v3/contents/generations/config", headers={**self.auth, "X-Request-Id": "abc123"})
        self.assertEqual(resp.headers.get("X-Request-Id"), "abc123")
        self.assertIn("abc123", self._log())

    def test_access_token_is_redacted_in_log(self):
        self.client.get("/download/output/nope.mp4?access_token=" + TOKEN)
        log = self._log()
        self.assertNotIn(TOKEN, log)
        self.assertIn("<redacted>", log)

    def test_forwarded_prefix_reported_once(self):
        # A gateway that forwards the prefix unstripped should still show it
        # exactly once in the log, matching what the browser asked for.
        self.client.get(
            "/phanmovie/api/v3/contents/generations/config",
            headers={**self.auth, "X-Forwarded-Prefix": "/phanmovie"},
        )
        log = self._log()
        self.assertIn("GET /phanmovie/api/v3/contents/generations/config -> 200", log)

    def test_server_errors_are_logged_as_warnings(self):
        # A 5xx that this process actually emitted must be obvious in the log —
        # it is the only way to distinguish it from a gateway-generated 5xx.
        # Flask seals the route table after the first request, so build a
        # throwaway app sharing the same output dir/access log for this one.
        from app.config import reset_settings_cache
        from app.server import create_app

        reset_settings_cache()
        app = create_app(start_workers=False)

        def _boom():
            raise RuntimeError("boom")

        app.add_url_rule("/__test_boom", "_boom", _boom)
        try:
            with self.assertLogs("app.access", level="WARNING") as captured:
                resp = app.test_client().get("/__test_boom")
        finally:
            reset_settings_cache()
        self.assertEqual(resp.status_code, 500)
        self.assertTrue(any("server-side" in m for m in captured.output))
        self.assertIn("GET /__test_boom -> 500", self._log())


class APIOnlyRoutingTests(unittest.TestCase):
    """API routing remains available after removing frontend hosting."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        os.environ["PHANMOVIE_OUTPUT_DIR"] = cls._tmp.name
        os.environ["PHANMOVIE_API_TOKEN"] = TOKEN
        from app.config import reset_settings_cache

        reset_settings_cache()
        from app.server import create_app

        cls.app = create_app(start_workers=False)
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        for key in ("PHANMOVIE_OUTPUT_DIR", "PHANMOVIE_API_TOKEN"):
            os.environ.pop(key, None)
        from app.config import reset_settings_cache

        reset_settings_cache()

    def test_frontend_routes_are_not_served(self):
        for path in ('/', '/console', '/assets/landing.js', '/demo/example1/demo.mp4',
                     '/static/index.html', '/assets/../_assets_/enhancement_guidance.md'):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.get_json()['error']['code'], 'not_found')
        self.assertIsNone(self.app.static_folder)

    def test_api_config_and_health_remain_accessible_under_proxy_prefix(self):
        headers = {'X-Forwarded-Prefix': '/media',
                   'X-Forwarded-Host': 'public.example.com', 'X-Forwarded-Proto': 'https'}
        response = self.client.get('/media/api/v3/contents/generations/config', headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['model'], 'phan-m1')
        self.assertIn('ti2vid_two_stages', response.json['console_advanced_defaults'])
        self.assertEqual(self.client.get('/media/health', headers=headers).status_code, 200)
        self.assertEqual(self.client.get('/media/console', headers=headers).status_code, 404)


if __name__ == "__main__":
    unittest.main()
