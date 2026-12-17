"""CPU regression tests for buffering before decode and cropping after it."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import NamedTuple
from unittest import TestCase, mock

import numpy as np

from phanmovie_executor.pipelines.tail_buffer import keep_video_frames, trim_decoded_output


class Output(NamedTuple):
    video: object
    audio: object
    num_frames: int
    tiling_config: object = None


@dataclass
class Audio:
    waveform: object
    sampling_rate: int


class TailBufferTests(TestCase):
    def test_prefix_crosses_chunks_and_drains_discarded_tail(self):
        decoded = []
        closed = []

        def video():
            try:
                for start, stop in [(0, 5), (5, 13), (13, 17)]:
                    decoded.append((start, stop))
                    yield np.arange(start, stop).reshape(-1, 1, 1, 1)
            finally:
                closed.append(True)

        frames = np.concatenate(list(keep_video_frames(video(), 9)))
        np.testing.assert_array_equal(frames[:, 0, 0, 0], np.arange(9))
        self.assertEqual(decoded, [(0, 5), (5, 13), (13, 17)])
        self.assertEqual(closed, [True])

    def test_short_decode_is_reported(self):
        with self.assertRaisesRegex(ValueError, 'fewer frames'):
            list(keep_video_frames(iter([np.zeros((8, 1, 1, 3))]), 9))

    def test_audio_and_metadata_use_saved_frame_budget(self):
        result = Output(iter([np.zeros((129, 1, 1, 3))]), Audio(np.ones((1, 2, 300000)), 48000), 129)
        out = trim_decoded_output(result, num_frames=121, fps=24)
        self.assertEqual(out.num_frames, 121)
        self.assertEqual(out.audio.waveform.shape[-1], 242000)
        self.assertEqual(sum(len(c) for c in out.video), 121)
        self.assertEqual(result.num_frames, 129)

    def test_dfr_explicit_auto_and_temporal_frame_budgets(self):
        # Exercise the real adapter against a tiny upstream stand-in; no model
        # loading, torch, GPU, or output files are required.
        class Auto:
            pass

        class FakeDFR:
            def __init__(self):
                self.duration_predictor = lambda *a, **kw: 121
                self.inputs = []
                self.drained = False

            def __call__(self, *, num_frames, temporal_upscalings, frame_rate, **kwargs):
                count = num_frames if isinstance(num_frames, int) else self.duration_predictor(None, None, frame_rate=frame_rate)
                self.inputs.append(count)
                count = (count - 1) * 2**temporal_upscalings + 1

                def video():
                    yield np.zeros((count, 1, 1, 3))
                    self.drained = True

                return Output(video(), None, count)

        generation = ModuleType('phanmovie_executor.pipelines.dfr.generation')
        generation.DFRGeneration = FakeDFR
        path = Path(__file__).resolve().parents[1] / 'phanmovie_executor/pipelines/dfr/pipeline.py'
        spec = importlib.util.spec_from_file_location('_test_tail_dfr', path)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict('sys.modules', {'phanmovie_executor.pipelines.dfr.generation': generation}):
            spec.loader.exec_module(module)
        for automatic in (False, True):
            for rounds in (0, 1, 2):
                with self.subTest(auto=automatic, rounds=rounds):
                    pipeline = module.TailBufferedDFRPipeline()
                    kwargs = {} if automatic else {'num_frames': 121}
                    out = pipeline(frame_rate=24, temporal_upscalings=rounds, **kwargs)
                    expected = 120 * 2**rounds + 1
                    self.assertEqual(pipeline.inputs, [129])
                    self.assertEqual(out.num_frames, expected)
                    self.assertEqual(sum(len(c) for c in out.video), expected)
                    self.assertTrue(pipeline.drained)
