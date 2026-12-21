"""CPU-only tests for ``phanmovie_service/preprocess.py`` and V3 generation.

    python3 -m unittest tests.test_preprocess -v

A tiny local HTTP server stands in for the rewrite model: it speaks real SSE,
so the streaming parser is exercised end to end without touching the network or
a GPU.
"""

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

CHUNKS = ["Wide tracking shot, ", "a man in a red jacket ", 'says, "We\'re late."']


class _PreprocessServerHolder:
    """Lazy shared fake-LLM server for classes that need one ad-hoc."""

    _server = None
    _thread = None

    @classmethod
    def get(cls):
        if cls._server is None:
            cls._server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
            cls._thread = threading.Thread(target=cls._server.serve_forever, daemon=True)
            cls._thread.start()
        return cls._server


class _FakeLLM(BaseHTTPRequestHandler):
    """Serves text or a structured answer over the requested transport."""

    captured: list[dict] = []
    fail_status = 0
    json_response: str | None = None  # structured answer for MSR requests

    def log_message(self, *_args):  # keep test output clean
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).captured.append({"path": self.path, "body": body,
                                    "auth": self.headers.get("Authorization")})
        if type(self).fail_status:
            payload = b'{"error":{"message":"model overloaded"}}'
            self.send_response(type(self).fail_status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            content = type(self).json_response
            chunks = CHUNKS
            if content is not None:
                # Neither delta contains the entire JSON answer.
                split = len(content) // 2
                chunks = [content[:split], content[split:]]
                self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"internal"}}]}\n\n')
            for chunk in chunks:
                frame = {"choices": [{"delta": {"content": chunk}}]}
                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            content = type(self).json_response
            payload = json.dumps({
                "choices": [{"message": {"content": content or "".join(CHUNKS)}}]
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)


class ImageInputTests(unittest.TestCase):
    """Only staged images can be inlined for the enhancer."""

    def test_media_helpers_reject_remote_paths_without_fetching(self):
        from app.media import local_media_path
        from app.workflows.base import RunHelpers
        from phanmovie_service.preprocess import PreprocessError, image_to_data_url

        url = "https://example.invalid/frame.png?signature=private-value"
        helpers = RunHelpers(job_id="test", output_dir="/unused", work_dir="/unused")
        for read, error in ((image_to_data_url, PreprocessError), (local_media_path, ValueError),
                            (helpers.fetch_image, ValueError)):
            with self.subTest(read=read), self.assertRaisesRegex(error, "absolute local path") as exc:
                read(url)
            self.assertNotIn("private-value", str(exc.exception))

    def test_local_image_inlined(self):
        import base64
        import tempfile
        from phanmovie_service.preprocess import image_to_data_url

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "frame.png")
            with open(path, "wb") as fh:
                fh.write(b"\x89PNG\r\n\x1a\nfake")
            out = image_to_data_url(path)
        self.assertTrue(out.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(out.split(",", 1)[1]), b"\x89PNG\r\n\x1a\nfake")

    def test_missing_file_raises(self):
        from phanmovie_service.preprocess import PreprocessError, image_to_data_url

        with self.assertRaises(PreprocessError) as error:
            image_to_data_url("/nonexistent/frame.png")
        self.assertEqual(error.exception.code, "E5001")

    def test_inline_limit_is_applied_before_base64_encoding(self):
        from phanmovie_service.preprocess import MAX_IMAGE_BYTES, PreprocessError, image_to_data_url

        with tempfile.NamedTemporaryFile(suffix=".png") as image:
            image.truncate(MAX_IMAGE_BYTES + 1)
            with self.assertRaises(PreprocessError) as error:
                image_to_data_url(image.name)
        self.assertEqual(error.exception.code, "E1003")

    def test_jpg_extension_maps_to_jpeg_mime(self):
        import tempfile
        from phanmovie_service.preprocess import image_to_data_url

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "frame.JPG")
            with open(path, "wb") as fh:
                fh.write(b"jpegbytes")
            out = image_to_data_url(path)
        self.assertTrue(out.startswith("data:image/jpeg;base64,"))


class PayloadShapeTests(unittest.TestCase):
    """Payload goes multi-part only when an image is attached."""

    def _cfg(self):
        from phanmovie_service.preprocess import EnhancerConfig

        return EnhancerConfig(base_url="http://x/v1", model="m", max_tokens=None)

    def test_temperature_from_environment(self):
        from unittest.mock import patch
        from app.config import get_settings, reset_settings_cache
        from phanmovie_service.preprocess import _payload, config_from_settings

        self.addCleanup(reset_settings_cache)
        for raw in (None, "", "0", "0.4"):
            env = {} if raw is None else {"PHANMOVIE_ENHANCER_TEMPERATURE": raw}
            with self.subTest(raw=raw), patch("app.config.load_env", return_value=env):
                cfg = config_from_settings(get_settings(reload=True))
                payload = _payload(cfg, "hi", "guidance", None)
                if raw:
                    self.assertEqual(payload["temperature"], float(raw))
                else:
                    self.assertNotIn("temperature", payload)

    def test_enhancer_token_budget_default_and_override(self):
        from unittest.mock import patch
        from app.config import get_settings, reset_settings_cache
        from phanmovie_service.preprocess import _payload, config_from_settings

        self.addCleanup(reset_settings_cache)
        for env, expected in (({}, 16384), ({"PHANMOVIE_ENHANCER_MAX_TOKENS": "2048"}, 2048)):
            with self.subTest(env=env), patch("app.config.load_env", return_value=env):
                cfg = config_from_settings(get_settings(reload=True))
                self.assertEqual(_payload(cfg, "hi", "guidance", None)["max_tokens"], expected)

    def test_t2v_payload_wraps_raw_prompt_in_task_header(self):
        from phanmovie_service.preprocess import _payload

        payload = _payload(self._cfg(), "hi", "guidance", None)
        content = payload["messages"][1]["content"]
        self.assertIsInstance(content, str)
        self.assertIn("hi", content)

    def test_i2v_payload_is_multipart_with_data_url(self):
        from phanmovie_service.preprocess import _image_payload

        payload = _image_payload(self._cfg(), "hi", "data:image/png;base64,AAA", "guidance", None)
        content = payload["messages"][1]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual([c["type"] for c in content], ["text", "image_url"])
        self.assertIn("hi", content[0]["text"])
        self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,AAA")


    def test_first_last_payload_attaches_both_images_in_order(self):
        from phanmovie_service.preprocess import _image_payload

        payload = _image_payload(self._cfg(), "hi", "data:image/png;base64,AAA", "g", None,
                                 "data:image/png;base64,BBB")
        content = payload["messages"][1]["content"]
        self.assertEqual([c["type"] for c in content], ["text", "image_url", "image_url"])
        self.assertEqual([c["image_url"]["url"] for c in content[1:]],
                         ["data:image/png;base64,AAA", "data:image/png;base64,BBB"])
        self.assertIn("closing frame", content[0]["text"])


class PreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FakeLLM.captured.clear()
        _FakeLLM.fail_status = 0
        from phanmovie_service.preprocess import EnhancerConfig

        self.cfg = EnhancerConfig(
            base_url=self.base,
            model="fake-model",
            api_key="sk-test",
            timeout_s=10.0,
            guidance_path="",
        )

    # ---------- module level ----------

    def test_chat_url_accepts_bare_base(self):
        from phanmovie_service.preprocess import EnhancerConfig

        for base in ("http://h/v1", "http://h/v1/", "http://h/v1/chat/completions"):
            cfg = EnhancerConfig(base_url=base, model="m")
            self.assertEqual(cfg.chat_url, "http://h/v1/chat/completions")

    def test_guidance_falls_back_when_file_missing(self):
        from phanmovie_service.preprocess import DEFAULT_SYSTEM_PROMPT, load_guidance

        self.assertEqual(load_guidance("/nonexistent/guidance.md"), DEFAULT_SYSTEM_PROMPT)

    def test_repo_guidance_file_is_useable(self):
        from phanmovie_service.preprocess import DEFAULT_GUIDANCE_PATH, DEFAULT_SYSTEM_PROMPT, load_guidance

        text = load_guidance(DEFAULT_GUIDANCE_PATH)
        self.assertTrue(os.path.isfile(DEFAULT_GUIDANCE_PATH))
        self.assertNotEqual(text, DEFAULT_SYSTEM_PROMPT)
        self.assertIn("提示词的六个关键要素", text)

        english_path = os.path.join(os.path.dirname(DEFAULT_GUIDANCE_PATH), "enhancement_guidance_en.md")
        self.assertIn("Six Crucial Elements of Your Prompt", load_guidance(english_path))

    def test_guidance_is_reloaded_after_edit(self):
        from phanmovie_service.preprocess import load_guidance

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "g.md")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("first")
            self.assertEqual(load_guidance(path), "first")
            os.utime(path, None)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("second version")
            self.assertEqual(load_guidance(path), "second version")

    def test_enhance_streams_and_joins(self):
        from phanmovie_service.preprocess import enhance, iter_enhance

        pieces = list(iter_enhance("a man runs", cfg=self.cfg))
        self.assertEqual(pieces, CHUNKS)
        self.assertEqual(enhance("a man runs", cfg=self.cfg), "".join(CHUNKS))

    def test_request_shape_sent_to_the_model(self):
        from phanmovie_service.preprocess import enhance

        enhance("a man runs", cfg=self.cfg, guidance="GUIDANCE")
        sent = _FakeLLM.captured[-1]
        self.assertEqual(sent["path"], "/v1/chat/completions")
        self.assertEqual(sent["auth"], "Bearer sk-test")
        self.assertEqual(sent["body"]["model"], "fake-model")
        self.assertTrue(sent["body"]["stream"])
        self.assertEqual([m["role"] for m in sent["body"]["messages"]], ["system", "user"])
        # the guidance file is sent verbatim — no app-side additions
        self.assertEqual(sent["body"]["messages"][0]["content"], "GUIDANCE")
        # prompt is wrapped in a task header; raw text must appear inside
        self.assertIn("a man runs", sent["body"]["messages"][1]["content"])

    def test_i2v_request_sends_image(self):
        import base64
        import tempfile
        from phanmovie_service.preprocess import enhance

        with tempfile.TemporaryDirectory() as tmp:
            frame = os.path.join(tmp, "frame.jpg")
            with open(frame, "wb") as fh:
                fh.write(b"jpeg")
            enhance("a man runs", cfg=self.cfg, guidance="GUIDANCE", image=frame)
        sent = _FakeLLM.captured[-1]
        content = sent["body"]["messages"][1]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0]["type"], "text")
        self.assertIn("a man runs", content[0]["text"])
        b64 = content[1]["image_url"]["url"].split(",", 1)[1]
        self.assertEqual(base64.b64decode(b64), b"jpeg")

    def test_model_error_raises_preprocess_error(self):
        from phanmovie_service.preprocess import PreprocessError, enhance

        _FakeLLM.fail_status = 500
        with self.assertRaises(PreprocessError) as ctx:
            enhance("x", cfg=self.cfg)
        self.assertIn("model overloaded", str(ctx.exception))

    def test_unconfigured_raises_clear_error(self):
        from phanmovie_service.preprocess import EnhancerConfig, EnhancerNotConfigured, enhance

        with self.assertRaises(EnhancerNotConfigured):
            enhance("x", cfg=EnhancerConfig())

    def test_predict_prompt_len_budgets_by_duration(self):
        from phanmovie_service.preprocess import predict_prompt_len

        self.assertEqual(predict_prompt_len(5), 75)
        self.assertEqual(predict_prompt_len(10), 150)
        self.assertEqual(predict_prompt_len(15), 225)
        self.assertEqual(predict_prompt_len(20), 250)
        self.assertEqual(predict_prompt_len(None), 200)  # unknown → legacy fallback
        self.assertEqual(predict_prompt_len(), 75)
        self.assertEqual(predict_prompt_len(7.5), 112)
        self.assertEqual(predict_prompt_len(60), 250)

    def test_word_hint_reaches_the_model(self):
        from phanmovie_service.preprocess import enhance

        enhance("x", cfg=self.cfg, guidance="G", duration=5)
        self.assertIn("< 75 words", _FakeLLM.captured[-1]["body"]["messages"][1]["content"])
        enhance("x", cfg=self.cfg, guidance="G", duration=15)
        self.assertIn("< 225 words", _FakeLLM.captured[-1]["body"]["messages"][1]["content"])

    def test_workflow_dispatch(self):
        from phanmovie_service import preprocess

        self.assertTrue(preprocess.supports("ti2vid_two_stages"))
        self.assertTrue(preprocess.supports("msr_two_stages"))
        with self.assertRaises(preprocess.PreprocessError):
            preprocess.run_for_job("unknown_workflow", "x", None)
        # MSR requires msr_refs; without them the dispatcher fails fast.
        with self.assertRaises(preprocess.PreprocessError) as ctx:
            preprocess.run_for_job("msr_two_stages", "x", None)
        self.assertIn("msr_refs", str(ctx.exception))


class MsrPreprocessTests(unittest.TestCase):
    """``preprocess_msr``: numbered-slot payload, JSON parse, assembly."""

    def _refs(self, subjects=2, background=True, audio=frozenset()):
        from phanmovie_service.preprocess_msr import MsrReferences

        return MsrReferences(
            subject_uris=tuple(f"/tmp/subj{i}.png" for i in range(1, subjects + 1)),
            background_uri="/tmp/bg.png" if background else None,
            audio_slots=audio,
        )

    def test_slot_numbering_background_is_last(self):
        refs = self._refs(subjects=2, background=True)
        self.assertEqual(refs.background_slot, 3)
        refs_no_bg = self._refs(subjects=3, background=False)
        self.assertIsNone(refs_no_bg.background_slot)
        self.assertEqual(refs_no_bg.num_images, 3)

    def test_audio_slot_must_point_at_a_subject(self):
        from phanmovie_service.preprocess import PreprocessError

        with self.assertRaises(PreprocessError) as error:
            self._refs(subjects=1, background=True, audio=frozenset({2})).validate_against("w")
        self.assertEqual(error.exception.code, "E1005")
        with self.assertRaises(PreprocessError) as error:
            self._refs(subjects=0, background=True).validate_against("w")
        self.assertEqual(error.exception.code, "E1004")
        # audio slot 3 is out of range regardless of images
        with self.assertRaises(PreprocessError):
            self._refs(subjects=3, audio=frozenset({3})).validate_against("w")
        # audio on subject 2 with 2 subjects + background is fine
        self._refs(subjects=2, background=True, audio=frozenset({2})).validate_against("w")

    def test_too_many_images_rejected(self):
        from phanmovie_service.preprocess import PreprocessError

        self._refs(subjects=4, background=True).validate_against("w")
        with self.assertRaises(PreprocessError):
            self._refs(subjects=5, background=True).validate_against("w")

    def test_payload_images_follow_slot_order(self):
        from phanmovie_service.preprocess import EnhancerConfig
        from phanmovie_service.preprocess_msr import _msr_payload

        cfg = EnhancerConfig(base_url="http://x/v1", model="m")
        payload = _msr_payload(
            cfg, "hello", ["data:image/png;base64,A", "data:image/png;base64,B",
                           "data:image/png;base64,C"],
            num_subjects=2, has_background=True, guidance="G", duration=None,
        )
        content = payload["messages"][1]["content"]
        urls = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
        self.assertEqual(urls, ["data:image/png;base64,A",
                                "data:image/png;base64,B",
                                "data:image/png;base64,C"])
        header = content[0]["text"]
        self.assertIn("hello", header)
        self.assertIn('"Image3"', header)  # background slot key is requested
        self.assertEqual(payload.get("response_format"), {"type": "json_object"})

    def test_parse_tolerates_fences_and_prose(self):
        import json as _json

        from phanmovie_service.preprocess_msr import parse_and_assemble

        body = _json.dumps({
            "Image1": "a woman with a red umbrella",
            "Image2": "a man in a grey coat",
            "Image3": "rainy Tokyo street at night",
            "enhanced_prompt": "Image1 and Image2 cross the street in Image3.",
        })
        raw = "Sure! Here is the JSON:\n```json\n" + body + "\n```\nHope that helps."
        assembled, parsed = parse_and_assemble(raw, self._refs(subjects=2, background=True))
        self.assertEqual(parsed["Image2"], "a man in a grey coat")
        self.assertEqual(
            assembled,
            "Image1: a woman with a red umbrella\n\n"
            "Image2: a man in a grey coat\n\n"
            "Image3: Scene. rainy Tokyo street at night\n\n"
            "Image1 and Image2 cross the street in Image3.",
        )

    def test_scene_prefix_added_by_assembler_not_duplicated(self):
        from phanmovie_service.preprocess_msr import parse_and_assemble

        import json as _json
        raw = _json.dumps({
            "Image1": "a cat",
            "Image2": "a sunlit kitchen",
            "enhanced_prompt": "Image1 walks across Image2.",
        })
        assembled, _ = parse_and_assemble(raw, self._refs(subjects=1, background=True))
        self.assertIn("Image2: Scene. a sunlit kitchen\n", assembled)
        self.assertNotIn("Scene. Scene.", assembled)

    def test_missing_background_key_is_an_error(self):
        import json as _json

        from phanmovie_service.preprocess import PreprocessError
        from phanmovie_service.preprocess_msr import parse_and_assemble

        raw = _json.dumps({
            "Image1": "a cat",
            "enhanced_prompt": "Image1 sits.",
        })
        with self.assertRaises(PreprocessError) as ctx:
            parse_and_assemble(raw, self._refs(subjects=1, background=True))
        self.assertIn("Image2", str(ctx.exception))

    def test_unexpected_key_is_ignored(self):
        import json as _json

        from phanmovie_service.preprocess_msr import parse_and_assemble

        raw = _json.dumps({
            "Image1": "a cat",
            "Image3": "ghost slot",
            "enhanced_prompt": "Image1 sits.",
        })
        assembled, _ = parse_and_assemble(raw, self._refs(subjects=1, background=False))
        self.assertEqual(assembled, "Image1: a cat\n\nImage1 sits.")

    def test_audio_lines_built_from_slots(self):
        import json as _json

        from phanmovie_service.preprocess_msr import parse_and_assemble

        raw = _json.dumps({
            "Image1": "a singer",
            "Image2": "a guitarist",
            "Image3": "a small stage",
            "enhanced_prompt": "Image1 and Image2 perform in Image3.",
        })
        assembled, _ = parse_and_assemble(
            raw, self._refs(subjects=2, background=True, audio=frozenset({1, 2}))
        )
        self.assertIn("Audio1: the reference audio belongs to Image1.\n", assembled)
        self.assertIn("Audio2: the reference audio belongs to Image2.\n", assembled)
        # audio blocks sit between image blocks and the narrative
        self.assertLess(assembled.index("Audio2:"), assembled.index("Image1 and Image2 perform"))

    def test_non_json_answer_raises_preprocess_error(self):
        from phanmovie_service.preprocess import PreprocessError
        from phanmovie_service.preprocess_msr import parse_and_assemble

        with self.assertRaises(PreprocessError):
            parse_and_assemble("definitely not json", self._refs(subjects=1, background=False))

    def test_enhance_msr_end_to_end_against_fake_llm(self):
        import json as _json

        from phanmovie_service import preprocess_msr
        from phanmovie_service.preprocess import EnhancerConfig

        model_text = _json.dumps({
            "Image1": "a barista",
            "Image2": "a quiet café",
            "enhanced_prompt": "Image1 works in Image2 as morning light enters.",
        })
        _FakeLLM.captured.clear()
        _FakeLLM.json_response = model_text
        try:
            with tempfile.TemporaryDirectory() as tmp:
                subj = os.path.join(tmp, "s.png")
                bg = os.path.join(tmp, "b.png")
                for path in (subj, bg):
                    with open(path, "wb") as fh:
                        fh.write(b"\x89PNG\r\n\x1a\nfake")
                refs = preprocess_msr.MsrReferences(
                    subject_uris=(subj,), background_uri=bg, audio_slots=frozenset({1})
                )
                cfg = EnhancerConfig(base_url=type(self)._server_base(), model="fake")
                assembled, info = preprocess_msr.enhance_msr(
                    "a barista at work", refs, cfg=cfg, workflow_name="msr_two_stages"
                )
        finally:
            _FakeLLM.json_response = None

        self.assertEqual(
            assembled,
            "Image1: a barista\n\n"
            "Image2: Scene. a quiet café\n\n"
            "Audio1: the reference audio belongs to Image1.\n\n"
            "Image1 works in Image2 as morning light enters.",
        )
        self.assertEqual(info["kind"], "msr_llm_rewrite")
        self.assertEqual(info["audio_slots"], [1])
        self.assertTrue(info["has_background"])
        # the request really carried two images in slot order
        sent = _FakeLLM.captured[-1]["body"]
        self.assertTrue(sent["stream"])
        content = sent["messages"][1]["content"]
        kinds = [c["type"] for c in content]
        self.assertEqual(kinds.count("image_url"), 2)
        self.assertEqual(sent["response_format"], {"type": "json_object"})

    @classmethod
    def _server_base(cls):
        server = _PreprocessServerHolder.get()
        return f"http://127.0.0.1:{server.server_address[1]}/v1"


class GenerationEnhancementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.llm = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLLM)
        threading.Thread(target=cls.llm.serve_forever, daemon=True).start()
        os.environ["PHANMOVIE_OUTPUT_DIR"] = cls._tmp.name
        os.environ["PHANMOVIE_ENHANCER_BASE_URL"] = (
            f"http://127.0.0.1:{cls.llm.server_address[1]}/v1"
        )
        os.environ["PHANMOVIE_ENHANCER_MODEL"] = "fake-model"
        os.environ["PHANMOVIE_ENHANCER_API_KEY"] = "sk-test"
        # The developer .env may point at a SOCKS proxy; the fake LLM is local.
        os.environ["PHANMOVIE_ENHANCER_PROXY"] = ""
        from app.config import reset_settings_cache

        reset_settings_cache()
        from app.server import create_app

        cls.app = create_app(start_workers=False)
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.llm.shutdown()
        cls.llm.server_close()
        cls._tmp.cleanup()
        for key in (
            "PHANMOVIE_OUTPUT_DIR", "PHANMOVIE_ENHANCER_BASE_URL",
            "PHANMOVIE_ENHANCER_MODEL", "PHANMOVIE_ENHANCER_API_KEY",
        ):
            os.environ.pop(key, None)
        from app.config import reset_settings_cache

        reset_settings_cache()

    def setUp(self):
        _FakeLLM.captured.clear()
        _FakeLLM.fail_status = 0
        _FakeLLM.json_response = None
        # Submissions run on a daemon thread now; stub the supervisor lookup so
        # the thread reaches the prompt-enhance call instead of dying on
        # "supervisor not initialized".
        class _FakeSupervisor:
            submitted: list = []

            def submit(self, job) -> str:
                self.submitted.append(job.id)
                return job.id

        self._fake_supervisor = _FakeSupervisor()
        self.app.extensions["supervisor_fn"] = lambda: self._fake_supervisor

    def tearDown(self):
        self.app.extensions.pop("supervisor_fn", None)

    def _wait_for(self, predicate, timeout_s: float = 5.0) -> None:
        """Spin until ``predicate()`` is truthy.

        The submission endpoint now kicks the prompt rewrite onto a daemon
        thread, so the enhancer's side effects (LLM call, metadata update) race
        with the test's assertions. Poll the predicate with a deadline instead
        of trying to re-synchronise with the worker.
        """
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("timed out waiting for background condition")

    def test_prompt_duration_for_enhance_from_job_params(self):
        from phanmovie_service.job_preprocess import prompt_duration_for_enhance
        from app.workflows.base import WorkflowParameters

        self.assertAlmostEqual(prompt_duration_for_enhance(
            WorkflowParameters(prompt="x", seconds=5)), 5)
        self.assertAlmostEqual(prompt_duration_for_enhance(
            WorkflowParameters(prompt="x", num_frames=121, fps=24)), 121 / 24)
        self.assertIsNone(prompt_duration_for_enhance(WorkflowParameters(prompt="x")))

    def _submit_msr(self, prompt, *, background=False):
        import base64
        from io import BytesIO
        from PIL import Image
        from phanmovie_router.protocol import TASKS

        buf = BytesIO()
        Image.new("RGB", (4, 4)).save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        return self.client.post(TASKS, json={
            "workflow": "msr_two_stages", "model": "phan-m1",
            "content": [{"type": "text", "text": prompt},
                        {"type": "image_url", "role": "reference_image", "image_url": {"url": url}}],
            "background_image": url if background else "skipped",
            "parameters": {"preprocess_prompt": True},
        })

    def test_video_submission_msr_preprocess_reaches_enhancer(self):
        _FakeLLM.json_response = json.dumps({"Image1": "a man", "enhanced_prompt": "Image1 walks."})
        resp = self._submit_msr("a man walks")
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        # enhancer ran (payload shape is MSR multipart w/ JSON response_format)
        self._wait_for(lambda: _FakeLLM.captured)
        sent = _FakeLLM.captured[-1]["body"]
        self.assertTrue(sent["stream"])
        self.assertEqual(sent.get("response_format"), {"type": "json_object"})
        content = sent["messages"][1]["content"]
        self.assertEqual([c["type"] for c in content].count("image_url"), 1)
        self._wait_for(lambda: self._fake_supervisor.submitted)

    def test_prompt_audit_in_task_metadata_when_preprocessing_succeeds(self):
        _FakeLLM.json_response = json.dumps({
            "Image1": "a woman in a red coat",
            "Image2": "snowy conifer forest",
            "enhanced_prompt": "Image1 walks through Image2.",
        })
        try:
            resp = self._submit_msr("a walk in the woods", background=True)
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            task_id = resp.get_json()["id"]
            record_path = os.path.join(self._tmp.name, f"{task_id}.json")

            def record_has_enhanced() -> bool:
                with open(record_path, encoding="utf-8") as fh:
                    return bool(json.load(fh)["request_metadata"]["prompt_preprocess"]["enhanced_prompt"])

            # Keep the fake response installed until the asynchronous rewrite
            # has persisted its result, not merely received the HTTP request.
            self._wait_for(record_has_enhanced)
        finally:
            _FakeLLM.json_response = None
        with open(record_path, encoding="utf-8") as fh:
            record = json.load(fh)["request_metadata"]["prompt_preprocess"]
        self.assertEqual(record["original_prompt"], "a walk in the woods")
        self.assertIn("Image1: a woman in a red coat", record["enhanced_prompt"])
        self.assertIn("Scene. snowy conifer forest", record["enhanced_prompt"])
        self.assertFalse(os.path.exists(os.path.join(self._tmp.name, "_prompts", f"{task_id}.json")))
        self.assertFalse(record["enhancement_fallback"])
        self.assertEqual(record["enhancement_error"], "")

    def test_prompt_audit_in_task_metadata_when_enhancer_fails(self):
        resp = self._submit_msr("invalid rewrite")
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        task_id = resp.get_json()["id"]
        record_path = os.path.join(self._tmp.name, f"{task_id}.json")

        self._wait_for(lambda: self.app.extensions["job_store"].get(task_id).status == "failed")
        with open(record_path, encoding="utf-8") as fh:
            job = json.load(fh)
        record = job["request_metadata"]["prompt_preprocess"]
        self.assertEqual(record["original_prompt"], "invalid rewrite")
        self.assertFalse(record["enhancement_fallback"])
        self.assertEqual(record["enhanced_prompt"], "")
        self.assertFalse(self._fake_supervisor.submitted)
        self.assertEqual(job["error"]["message"], "输入内容不合法，请修改提示词后重试")


if __name__ == "__main__":
    unittest.main()
