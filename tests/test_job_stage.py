"""Stage-tracking surface on ``Job`` / ``JobStore``.

The async submission pipeline reports fine-grained progress via
``Job.stage``, surfaced to clients at ``metadata.stage``. These tests pin the
serialisation and the store's setters so a regression in either can't silently
break the web UI's stage-by-stage display.

    python3 -m unittest tests.test_job_stage -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class JobStageTests(unittest.TestCase):
    def _store(self):
        from app.jobs import JobStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return JobStore(), tmp.name

    def test_stage_is_recorded_separately_from_status(self):
        store, out = self._store()
        job = store.create(
            workflow_name="msr_two_stages",
            parameters={"prompt": "x", "width": 640, "height": 640},
            output_root=out,
        )
        self.assertIsNone(job.stage)

        store.set_stage(job.id, "preprocessing")
        snap = store.get(job.id)
        self.assertEqual(snap.stage, "preprocessing")
        self.assertEqual(snap.status, "queued")

    def test_parameters_replaced_by_async_rewrite(self):
        store, out = self._store()
        job = store.create(
            workflow_name="msr_two_stages",
            parameters={"prompt": "raw", "width": 640, "height": 640},
            output_root=out,
        )
        store.set_parameters(job.id, {"prompt": "rewritten", "width": 640, "height": 640})
        self.assertEqual(store.get(job.id).parameters["prompt"], "rewritten")

    def test_terminal_states_clear_stage(self):
        store, out = self._store()
        job = store.create(
            workflow_name="msr_two_stages",
            parameters={"prompt": "x", "width": 640, "height": 640},
            output_root=out,
        )
        store.set_stage(job.id, "stage_2")
        store.mark_completed(job.id, {"video_path": "/tmp/x.mp4"})
        self.assertIsNone(store.get(job.id).stage)

        job2 = store.create(
            workflow_name="msr_two_stages",
            parameters={"prompt": "y", "width": 640, "height": 640},
            output_root=out,
        )
        store.set_stage(job2.id, "decode")
        store.mark_failed(job2.id, "boom")
        self.assertIsNone(store.get(job2.id).stage)

    def test_request_metadata_and_stage_coexist(self):
        """``metadata.stage`` and request metadata must not clobber each other."""
        store, out = self._store()
        job = store.create(
            workflow_name="msr_two_stages",
            parameters={"prompt": "x", "width": 640, "height": 640},
            output_root=out,
        )
        store.set_stage(job.id, "preprocessing")
        store.set_request_metadata(job.id, {"prompt_preprocess": {"model": "fake"}})
        record = store.get(job.id)
        self.assertEqual(record.stage, "preprocessing")
        self.assertEqual(record.request_metadata["prompt_preprocess"], {"model": "fake"})


if __name__ == "__main__":
    unittest.main()
