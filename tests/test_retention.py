"""Disk lifecycle, restart recovery and deletion-boundary regression tests."""
import json
import base64
import os
from pathlib import Path
import tempfile
import time
from unittest import TestCase, mock

from app.jobs import JobStore, new_job_id
from app.cluster.request_archive import archive_dir


class RetentionTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'outputs'
        self.root.mkdir()
        self.now = time.time()
        self.store = JobStore(retention_hours=24, output_root=str(self.root))

    def job(self, hours=0, **params):
        with mock.patch('app.jobs.time.time', return_value=self.now - hours*3600):
            return self.store.create(workflow_name='dfr_msr', parameters={'prompt':'raw', **params},
                                     output_root=str(self.root))

    def files(self, job):
        work = Path(job.work_dir)
        (work/'image.png').write_bytes(b'image')
        (work/'audio.mp3').write_bytes(b'audio')
        (self.root/(job.id+'.mp4')).write_bytes(b'video')
        (self.root/(job.id+'.cli.log')).write_text('log')
        (self.root/'_prompts').mkdir(exist_ok=True)
        (self.root/'_prompts'/(job.id+'.json')).write_text('{"prompt":"raw"}')

    def test_default_retention_is_24_hours_from_creation(self):
        store = JobStore(output_root=str(self.root))
        job = store.create(workflow_name='dfr_msr', parameters={}, output_root=str(self.root))
        self.files(job)
        video = self.root / (job.id + '.mp4')
        store.mark_completed(job.id, {'video_path': str(video)})
        deadline = job.requested_at + 24 * 3600
        self.assertEqual(job.expires_at, deadline)
        self.assertEqual(store.reap_expired(deadline - 1), 0)
        self.assertTrue(video.exists())
        self.assertEqual(store.reap_expired(deadline + 1), 1)
        self.assertFalse(video.exists())

    def test_expired_task_removes_all_owned_files_but_not_external_sources(self):
        external = Path(self.tmp.name)/'source.png'
        external.write_bytes(b'keep')
        job = self.job(25, image=str(external))
        self.files(job)
        self.store.mark_completed(job.id, {'video_path':str(self.root/(job.id+'.mp4'))})
        self.assertEqual(self.store.reap_expired(self.now), 1)
        self.assertIsNone(self.store.get(job.id))
        for path in (self.root/(job.id+'.json'), self.root/(job.id+'.mp4'),
                     self.root/(job.id+'.cli.log'), Path(job.work_dir),
                     self.root/'_prompts'/(job.id+'.json')):
            self.assertFalse(path.exists(), path)
        self.assertEqual(external.read_bytes(), b'keep')

    def test_running_and_preprocessing_are_protected_then_reaped(self):
        job = self.job(25)
        self.files(job)
        self.assertTrue(self.store.mark_in_progress(job.id, 0))
        preprocessing = self.job(25)
        self.store.set_stage(preprocessing.id, 'preprocessing')
        self.assertEqual(self.store.reap_expired(self.now), 0)
        with self.assertRaises(ValueError):
            self.store.delete(job.id)
        self.store.mark_failed(job.id, 'done')
        self.store.mark_failed(preprocessing.id, 'done')
        self.assertEqual(self.store.reap_expired(self.now), 2)
        self.assertFalse(self.store.mark_in_progress(job.id, 0))

    def test_queued_expiry_prevents_later_dispatch(self):
        job = self.job(25)
        self.assertEqual(self.store.reap_expired(self.now), 1)
        self.assertFalse(self.store.mark_in_progress(job.id, 0))

    def test_restart_restores_recent_results_purges_expired_and_migrates_prompts(self):
        old, recent = self.job(25), self.job(1)
        for job in (old, recent):
            self.files(job)
            self.store.mark_completed(job.id, {'video_path':str(self.root/(job.id+'.mp4'))})
        legacy = self.root/'_prompts'/(recent.id+'.json')
        legacy.write_text(json.dumps({'prompt':'original', 'enhanced_prompt':'enhanced',
                                      'enhancement_fallback':False, 'enhancement_error':''}))
        # Old tasks may have lacked a prompt audit in their primary metadata.
        meta = self.root/(recent.id+'.json')
        raw=json.loads(meta.read_text());raw['request_metadata']={};meta.write_text(json.dumps(raw))
        interrupted = self.job(1)
        self.store.mark_in_progress(interrupted.id, 0)
        restored = JobStore(retention_hours=24, output_root=str(self.root))
        self.assertIsNone(restored.get(old.id))
        self.assertFalse(Path(old.work_dir).exists())
        self.assertEqual(restored.get(recent.id).status, 'completed')
        audit=restored.get(recent.id).request_metadata['prompt_preprocess']
        self.assertEqual((audit['original_prompt'],audit['enhanced_prompt']),('original','enhanced'))
        self.assertFalse(legacy.exists())
        self.assertEqual(restored.get(interrupted.id).error['code'],'server_restarted')

    def test_orphans_and_legacy_uploads_are_reaped_without_new_uploads(self):
        orphan = new_job_id()
        work = self.root/'_scratch'/orphan
        work.mkdir(parents=True);(work/'ref.wav').write_bytes(b'audio')
        upload=self.root/'_uploads'/'old.png';upload.parent.mkdir();upload.write_bytes(b'image')
        video=self.root/(orphan+'.mp4');video.write_bytes(b'video')
        other=self.root/'user_notes.json';other.write_text('keep')
        for path in (work,upload,video):
            os.utime(path,(self.now-25*3600,)*2)
        self.store.reap_expired(self.now)
        self.assertFalse(work.exists());self.assertFalse(upload.exists());self.assertFalse(video.exists())
        self.assertTrue(other.exists())

    def test_shared_upload_not_deleted_until_last_retained_task_is_removed(self):
        upload=self.root/'_uploads'/'shared.png';upload.parent.mkdir();upload.write_bytes(b'image')
        alias = Path(self.tmp.name) / 'shared-mount'
        alias.symlink_to(self.root, target_is_directory=True)
        old=self.job(25,image=str(upload));recent=self.job(1,image=str(alias/'_uploads'/upload.name))
        self.store.mark_completed(old.id,{})
        self.store.mark_completed(recent.id,{})
        os.utime(upload,(self.now-26*3600,)*2)
        self.store.reap_expired(self.now)
        self.assertTrue(upload.exists())
        self.store.delete(recent.id)
        self.assertFalse(upload.exists())

    def test_scratch_symlink_does_not_delete_external_tree(self):
        job=self.job(25)
        Path(job.work_dir).rmdir()
        external=Path(self.tmp.name)/'external';external.mkdir();(external/'keep').write_bytes(b'keep')
        Path(job.work_dir).symlink_to(external,target_is_directory=True)
        self.store.mark_failed(job.id,'done')
        self.store.reap_expired(self.now)
        self.assertTrue((external/'keep').exists())
        self.assertFalse(Path(job.work_dir).is_symlink())

    def test_pre_upgrade_job_recovers_original_input_and_committed_rewrite(self):
        job = self.job(25)
        original = b'original encoded frame'
        (Path(job.work_dir) / 'input.json').write_text(json.dumps({
            'prompt': 'normalized prompt', 'image': base64.b64encode(original).decode(),
            'last_image': 'https://example.invalid/image.jpg?signature=private-value',
            'reference_images': ['invalid-base64', 'HTTP://example.invalid/ref.png'],
        }))
        frame = Path(job.work_dir) / 'first_frame.png'
        frame.write_bytes(b'normalized png')
        self.store.set_parameters(job.id, {'prompt': 'rewritten', 'image': str(frame)})
        self.store.set_request_metadata(job.id, {'v3': {}, 'prompt_preprocess': {
            'original_prompt': 'normalized prompt', 'enhanced_prompt': 'rewritten',
        }})
        self.store.mark_completed(job.id, {})
        self.assertEqual(self.store.reap_expired(self.now), 1)
        archive = archive_dir(job)
        record = json.loads((archive / 'request.json').read_text())
        self.assertTrue(record['recovered_from_job'])
        self.assertEqual((archive / record['images'][0]['file']).read_bytes(), original)
        self.assertEqual(record['images'], [{'role': 'first_frame', 'file': 'image-1.img'}])
        self.assertEqual({p.name for p in archive.iterdir()}, {'request.json', 'rewrite.json', 'image-1.img'})
        self.assertNotIn('private-value', (archive / 'request.json').read_text())
        self.assertEqual(json.loads((archive / 'rewrite.json').read_text())['enhanced_prompt'], 'rewritten')

    def test_archive_cleanup_leaves_unrecognized_names_and_symlinks(self):
        parent = self.root / '_request_archive'
        parent.mkdir()
        notes = parent / 'notes'
        notes.mkdir()
        link = parent / '2000-01-01'
        link.symlink_to(notes)
        (notes / 'keep').write_text('keep')
        (parent / '20000102').mkdir()
        self.store.reap_expired(self.now)
        self.assertTrue(link.is_symlink())
        self.assertEqual((notes / 'keep').read_text(), 'keep')
        self.assertTrue((parent / '20000102').is_dir())
