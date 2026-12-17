"""Regression: a pipeline decorator does not cover consumption of its iterator."""
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest import TestCase, mock
import tempfile

from phanmovie_executor.pipelines.msr.run import _generate_and_encode


class LazyDecodeTests(TestCase):
    def test_all_chunks_are_consumed_inside_inference_context(self):
        active = False
        events = []

        @contextmanager
        def inference_mode():
            nonlocal active
            previous, active = active, True
            try:
                yield
            finally:
                active = previous

        def chunks():
            for i in range(3):
                self.assertTrue(active, "lazy decoder escaped inference mode")
                events.append(i)
                yield i

        result = SimpleNamespace(video=chunks(), audio="audio", num_frames=121, tiling_config="tiles")
        request = SimpleNamespace(fps=24)

        def pipeline(req):
            self.assertTrue(active)
            self.assertIs(req, request)
            return result

        def encode_video(**kwargs):
            self.assertEqual(kwargs["audio"], "audio")
            self.assertEqual(kwargs["fps"], 24)
            self.assertEqual(kwargs["video_chunks_number"], 3)
            self.assertEqual(list(kwargs["video"]), [0, 1, 2])

        torch = ModuleType("torch")
        torch.inference_mode = inference_mode
        vae = ModuleType("phanmovie_executor.pipelines.tiling")
        vae.get_video_chunks_number = mock.Mock(return_value=3)
        media = ModuleType("phanmovie_executor.pipelines.media_output")
        media.encode_video = encode_video
        modules = {"torch": torch, "phanmovie_executor.pipelines.tiling": vae,
                   "phanmovie_executor.pipelines.media_output": media}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("sys.modules", modules):
            self.assertIs(_generate_and_encode(pipeline, request, tmp + "/out.mp4"), result)
        vae.get_video_chunks_number.assert_called_once_with(121, "tiles")
        self.assertEqual(events, [0, 1, 2])
        self.assertFalse(active)

    def test_decoder_error_propagates_and_context_is_restored(self):
        active = False

        @contextmanager
        def inference_mode():
            nonlocal active
            active = True
            try:
                yield
            finally:
                active = False

        def chunks():
            self.assertTrue(active)
            yield "first chunk"
            raise RuntimeError("decoder failure")

        torch = SimpleNamespace(inference_mode=inference_mode)
        vae = SimpleNamespace(get_video_chunks_number=lambda *args: 1)
        media = SimpleNamespace(encode_video=lambda **kw: list(kw["video"]))
        result = SimpleNamespace(video=chunks(), audio=None, num_frames=9, tiling_config=None)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("sys.modules", {
            "torch": torch, "phanmovie_executor.pipelines.tiling": vae,
            "phanmovie_executor.pipelines.media_output": media,
        }):
            with self.assertRaisesRegex(RuntimeError, "decoder failure"):
                _generate_and_encode(lambda req: result, SimpleNamespace(fps=24), tmp + "/out.mp4")
        self.assertFalse(active)
