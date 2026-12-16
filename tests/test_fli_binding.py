"""CPU regressions for endpoint timing and causal-latent CLI binding."""
from unittest import TestCase

from pydantic import ValidationError

from phanmovie_executor.worker.cli_runner import build_cli_argv, last_image_frame_index
from phanmovie_executor.worker.messages import JobMessage
from app.workflows.base import WorkflowParameters, resolve_frame_budget


class FliBindingTests(TestCase):
    def argv(self, **overrides):
        params = dict(prompt='a continuous transition', width=640, height=384,
                      seconds=5, fps=24, image='/first.png', last_image='/last.png')
        params.update(overrides)
        msg = JobMessage('vid_test', 'ti2vid_two_stages', params, '/out', '/scratch')
        return build_cli_argv(msg, settings_snapshot={
            'transformer_path': '/dev', 'text_encoder_path': '/text',
            'video_vae_path': '/video', 'audio_vae_path': '/audio',
        })

    def test_five_seconds_keeps_121_frames_and_binds_only_the_terminal_latent(self):
        argv = self.argv()
        self.assertEqual(argv[argv.index('--num-frames')+1], '121')
        self.assertEqual(argv[argv.index('--frame-rate')+1], '24')
        images = [argv[i+1:i+5] for i, value in enumerate(argv) if value == '--image']
        self.assertEqual(images[0][:3], ['/first.png', '0', '1.0'])
        self.assertEqual(images[1], ['/last.png', '113', '0.7', 'replace'])
        # The final block covers eight pixel frames, not the last two seconds.
        self.assertEqual(121 - int(images[1][1]), 8)

    def test_causal_boundary_across_durations_and_frame_rates(self):
        for seconds, fps in ((1, 24), (5, 24), (5, 30), (10, 24), (20, 60)):
            frames = resolve_frame_budget(None, seconds, fps)
            index = last_image_frame_index(frames)
            self.assertEqual((index - 1) % 8, 0)
            self.assertEqual((index - 1) // 8 + 1, (frames - 1) // 8)
            self.assertEqual(index + 8, frames)
        self.assertEqual(last_image_frame_index(9), 1)

    def test_explicit_strength_including_zero_is_preserved(self):
        for strength in (0, 0.4, 0.7, 1):
            argv = self.argv(last_image_strength=strength)
            images = [argv[i+1:i+5] for i, value in enumerate(argv) if value == '--image']
            self.assertEqual(float(images[1][2]), strength)
            self.assertEqual(images[1][3], 'replace')

    def test_schema_rejects_removed_binding_and_worker_rejects_invalid_grid(self):
        for binding in ('guide', 'replace'):
            with self.assertRaises(ValidationError):
                WorkflowParameters(prompt='x', last_image_binding=binding)
        for frames in (0, 8, 120, 121.0, True):
            with self.assertRaises(ValueError):
                last_image_frame_index(frames)

    def test_first_frame_only_requests_do_not_gain_a_last_frame_condition(self):
        argv = self.argv(last_image=None)
        self.assertEqual(argv.count('--image'), 1)
