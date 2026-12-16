"""Progress derivation from the upstream CLI log.

    python3 -m unittest tests.test_progress -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class CliLogProgressTests(unittest.TestCase):
    def _tracker(self):
        from phanmovie_executor.progress import CliLogProgress

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "job.cli.log")
        open(path, "wb").close()
        return CliLogProgress(path), path

    @staticmethod
    def _append(path, text):
        with open(path, "ab") as fh:
            fh.write(text.encode("utf-8"))

    def test_zero_before_any_marker(self):
        t, _ = self._tracker()
        self.assertEqual(t.poll(), 0)

    def test_missing_log_is_zero(self):
        from phanmovie_executor.progress import CliLogProgress

        self.assertEqual(CliLogProgress("/nonexistent/x.cli.log").poll(), 0)

    def test_full_run_is_monotonic_and_below_100(self):
        t, path = self._tracker()
        seen = [t.poll()]
        self._append(path, "INFO:x:Plan: 1 chunks\n")
        self._append(path, "INFO:x:Building text encoder from /a\n")
        seen.append(t.poll())
        self._append(path, "INFO:x:Prompt encoding complete\n")
        seen.append(t.poll())
        self._append(path, "INFO:x:Running denoising loop (30 steps, video latent (1,))\n")
        for i in range(0, 31):
            self._append(path, f"\r {i * 100 // 30:3d}%|#| {i}/30 [00:01<00:01, 1.0s/it]")
            seen.append(t.poll())
        self.assertEqual(seen[-1], 80)
        self._append(path, "\nINFO:x:Running denoising loop (3 steps, video latent (1,))\n")
        for i in range(0, 4):
            self._append(path, f"\r {i}/3 [00:01<00:01, 1.0s/it]")
            seen.append(t.poll())
        self.assertEqual(seen[-1], 92)
        self._append(path, "\nINFO:x:Building video decoder from /v\n")
        seen.append(t.poll())
        self._append(path, "\r100%|##| 1/1 [00:00<00:00, 1.4it/s]\n")
        seen.append(t.poll())
        self.assertEqual(seen, sorted(seen))
        self.assertTrue(all(isinstance(v, int) and 0 <= v <= 99 for v in seen))
        self.assertEqual(seen[-1], 99)

    def test_partial_tqdm_line_is_picked_up_without_newline(self):
        t, path = self._tracker()
        self._append(path, "INFO:x:Running denoising loop (30 steps, video latent (1,))\n")
        self._append(path, "  50%|#| 15/30 [00:07<00:07, 1.0s/it]")
        # 5 + 75 * 15/30 = 42.5 -> 42
        self.assertEqual(t.poll(), 42)

    def test_job_store_progress_is_monotonic_and_capped(self):
        from app.jobs import JobStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = JobStore()
        job = store.create(
            workflow_name="ti2vid_two_stages",
            parameters={"prompt": "x", "width": 256, "height": 256},
            output_root=tmp.name,
        )
        self.assertEqual(job.progress, 0)
        store.set_progress(job.id, 40)  # ignored: still queued
        self.assertEqual(store.get(job.id).progress, 0)
        self.assertTrue(store.mark_in_progress(job.id, gpu_index=0))
        self.assertEqual(store.get(job.id).progress, 0)
        store.set_progress(job.id, 40)
        store.set_progress(job.id, 30)
        self.assertEqual(store.get(job.id).progress, 40)
        store.set_progress(job.id, 100)
        self.assertEqual(store.get(job.id).progress, 99)


if __name__ == "__main__":
    unittest.main()
