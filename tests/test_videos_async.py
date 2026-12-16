"""V3 task submission and background prompt rewriting."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phanmovie_router.protocol import TASKS

TOKEN = "test-token"


class _FakeLLM(BaseHTTPRequestHandler):
    """Non-streaming chat-completions stub used by the async tests."""

    release: threading.Event | None = None
    captured: list[dict] = []
    json_response: str | None = None

    def log_message(self, *_args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).captured.append({"path": self.path, "body": body})
        if self.release is not None:
            self.release.wait(5)
        content = type(self).json_response or "enhanced!"
        payload = json.dumps({
            "choices": [{"message": {"content": content}}]
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class _FakeSupervisor:
    """Record submissions without spinning up real GPU worker lanes."""

    def __init__(self):
        self.submitted: list[str] = []

    def submit(self, job) -> str:
        self.submitted.append(job.id)
        return job.id


class AsyncSubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.llm = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
        threading.Thread(target=cls.llm.serve_forever, daemon=True).start()
        os.environ["PHANMOVIE_OUTPUT_DIR"] = cls._tmp.name
        os.environ["PHANMOVIE_API_TOKEN"] = TOKEN
        os.environ["PHANMOVIE_ENHANCER_BASE_URL"] = (
            f"http://127.0.0.1:{cls.llm.server_address[1]}/v1"
        )
        os.environ["PHANMOVIE_ENHANCER_MODEL"] = "fake"
        os.environ["PHANMOVIE_ENHANCER_API_KEY"] = "sk"
        os.environ["PHANMOVIE_ENHANCER_PROXY"] = ""
        from app.config import reset_settings_cache

        reset_settings_cache()
        from app.server import create_app

        cls.app = create_app(start_workers=False)
        cls.client = cls.app.test_client()
        cls.auth = {"Authorization": f"Bearer {TOKEN}"}
        cls.supervisor = _FakeSupervisor()
        cls.app.extensions["supervisor_fn"] = lambda: cls.supervisor

    @classmethod
    def tearDownClass(cls):
        cls.llm.shutdown()
        cls.llm.server_close()
        cls._tmp.cleanup()
        for key in (
            "PHANMOVIE_OUTPUT_DIR", "PHANMOVIE_API_TOKEN", "PHANMOVIE_ENHANCER_BASE_URL",
            "PHANMOVIE_ENHANCER_MODEL", "PHANMOVIE_ENHANCER_API_KEY",
            "PHANMOVIE_ENHANCER_PROXY",
        ):
            os.environ.pop(key, None)
        from app.config import reset_settings_cache

        reset_settings_cache()

    def setUp(self):
        _FakeLLM.captured.clear()
        _FakeLLM.json_response = None
        self.supervisor.submitted.clear()

    def _wait_for(self, predicate, timeout_s: float = 5.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("timed out waiting for background condition")

    def _post(self, prompt, enhance):
        return self.client.post(TASKS, json={
            "model": "phan-m1",
            "content": [{"type": "text", "text": prompt}],
            "parameters": {"preprocess_prompt": enhance},
        })

    def _get(self, job_id):
        return self.client.get(f"{TASKS}/{job_id}").get_json()

    def test_post_returns_before_enhancement_finishes(self):
        gate = threading.Event()
        _FakeLLM.release = gate
        try:
            response = self._post("a man runs", True)
            self.assertEqual(response.status_code, 200, response.json)
            task_id = response.json["task_id"]
            self._wait_for(lambda: _FakeLLM.captured)
            snap = self._get(task_id)
            self.assertEqual(snap["status"], "queued")
            self.assertEqual(snap["metadata"]["stage"], "preprocessing")
        finally:
            gate.set()
            _FakeLLM.release = None
        self._wait_for(lambda: task_id in self.supervisor.submitted)
        self.assertEqual(self._get(task_id)["metadata"]["stage"], "queued")

    def test_enhancer_failure_falls_back_and_clears_stage(self):
        """LLM offline → original prompt is used; job still submits; stage clears."""
        # Patch ``preprocess.run_for_job`` so any code path that reaches the
        # enhancer blows up. Because the rewrite runs on a daemon thread, the
        # patch must stay active while the thread runs — keep the with-block
        # around the wait, not just the HTTP POST.
        from unittest.mock import patch

        from phanmovie_service import preprocess

        with patch.object(
            preprocess, "run_for_job",
            side_effect=preprocess.PreprocessError("fake unreachable"),
        ):
            resp = self._post("fallback works", True)
            self._wait_for(lambda: self.supervisor.submitted)

        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        job_id = resp.get_json()["id"]
        snap = self._get(job_id)
        self.assertEqual(snap["metadata"]["stage"], "queued")
        self.assertNotEqual(snap["status"], "failed")

        # Task metadata records the fallback for triage.
        rec_path = os.path.join(self._tmp.name, f"{job_id}.json")
        with open(rec_path, encoding="utf-8") as fh:
            rec = json.load(fh)["request_metadata"]["prompt_preprocess"]
        self.assertTrue(rec["enhancement_fallback"])
        self.assertEqual(rec["original_prompt"], "fallback works")
        self.assertEqual(rec["enhanced_prompt"], "")

    def test_preprocess_disabled_skips_stage(self):
        response = self._post("no rewrite please", False)
        self.assertEqual(response.status_code, 200, response.json)
        task_id = response.json["task_id"]
        self._wait_for(lambda: task_id in self.supervisor.submitted)
        self.assertEqual(self._get(task_id)["metadata"]["stage"], "queued")
        self.assertEqual(_FakeLLM.captured, [])


if __name__ == "__main__":
    unittest.main()
