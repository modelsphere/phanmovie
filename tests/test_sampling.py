import math
from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch") is not None, "executor tensor dependencies are required")
class FlowSigmaTests(TestCase):
    def test_msr_schedule_matches_double_precision_at_maximum_resolution(self):
        import torch
        from phanmovie_executor.models.sampling import flow_sigmas

        # 13, 19 and 20 seconds at 24 fps and 1920x1920. The original schedule
        # collapsed adjacent steps in the first two cases and produced NaNs in the last.
        for latent_frames in (40, 58, 61):
            with self.subTest(latent_frames=latent_frames):
                tokens = latent_frames * 30 * 30
                sigmas = flow_sigmas(30, tokens)
                shift = 0.95 + (tokens - 1024) * (2.05 - 0.95) / (4096 - 1024)
                gain = math.exp(shift)
                time = torch.linspace(1, 0, 31, dtype=torch.float64)
                remaining = 1 - gain / (gain + (time[:-1].reciprocal() - 1))
                expected = time.clone()
                expected[:-1] = 1 - 0.9 * remaining / remaining[-1]
                torch.testing.assert_close(sigmas, expected.float(), rtol=1e-6, atol=1e-7)
                self.assertTrue((sigmas[:-1] > sigmas[1:]).all().item())

    def test_schedule_handles_shifts_beyond_exp_range(self):
        import torch
        from phanmovie_executor.models.sampling import flow_sigmas

        # A long explicit duration can give a shift beyond the range of exp().
        sigmas = flow_sigmas(30, 2_000_000)
        self.assertTrue(torch.isfinite(sigmas).all().item())
        self.assertTrue((sigmas[:-1] > sigmas[1:]).all().item())
        torch.testing.assert_close(sigmas[[0, -2, -1]], torch.tensor([1.0, 0.1, 0.0]))

    def test_well_resolved_schedules_retain_float32_rounding(self):
        import torch
        from phanmovie_executor.models.sampling import flow_sigmas

        for tokens in (4096, 61 * 17 * 30, 37 * 30 * 30):
            with self.subTest(tokens=tokens):
                grid = torch.linspace(1, 0, 31, dtype=torch.float32)
                gain = math.exp(0.95 + (tokens - 1024) * (2.05 - 0.95) / 3072)
                remaining = 1 - gain / (gain + (grid[:-1].reciprocal() - 1))
                grid[:-1] = 1 - remaining / (remaining[-1] / 0.9)
                self.assertTrue(torch.equal(flow_sigmas(30, tokens), grid))
