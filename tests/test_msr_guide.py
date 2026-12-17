"""CPU-only unit tests for the MSR guide math and request schema.

Run from the repo root:

    python3 -m unittest discover -s tests -v

No GPU, no model weights: every test either builds tiny random tensors or
reads the MSR LoRA's safetensors header (metadata + slot-embedding shapes).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from safetensors.torch import save_file

from phanmovie_executor.pipelines.msr.guide import (
    MAX_SUBJECT_SLOTS,
    ReferenceImage,
    audio_slot_window,
    audio_tokens_from_latent,
    build_audio_reference_item,
    estimate_reference_tokens,
    maximum_audio_tokens,
    resize_reference,
    slot_order,
    validate_audio_layout,
    validate_reference_layout,
)

VIDEO_SCALE = (8, 32, 32)


def _scale():
    from phanmovie_executor.models.video_encoder import ScaleFactors

    return ScaleFactors(*VIDEO_SCALE)


class SlotEmbeddingTests(unittest.TestCase):
    def test_fourier_mlp_matches_reference_formula(self):
        from phanmovie_executor.pipelines.msr.msr_lora import SlotEmbedding

        freqs = torch.tensor([0.5, 1.0, 2.0])
        w0 = torch.randn(4, 1 + 2 * 3)
        b0 = torch.randn(4)
        w2 = torch.randn(8, 4)
        b2 = torch.randn(8)
        emb = SlotEmbedding(freqs, w0, b0, w2, b2)

        slot = 3
        scaled = torch.tensor(slot / 16.0)
        phases = scaled * freqs
        features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases)))
        expected = torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(features, w0, b0)), w2, b2
        )
        torch.testing.assert_close(emb(slot, device=torch.device("cpu"), dtype=torch.float32), expected)

    def test_slot_id_changes_embedding(self):
        from phanmovie_executor.pipelines.msr.msr_lora import SlotEmbedding

        emb = SlotEmbedding(
            torch.linspace(0.1, 1.0, 16),
            torch.randn(8, 33),
            torch.zeros(8),
            torch.randn(128, 8),
            torch.zeros(128),
        )
        a = emb(1, device=torch.device("cpu"), dtype=torch.float32)
        b = emb(2, device=torch.device("cpu"), dtype=torch.float32)
        self.assertEqual(a.shape, (128,))
        self.assertFalse(torch.allclose(a, b))


class GuideGeometryTests(unittest.TestCase):
    def _tools(self, frames=5, height=2, width=2):
        from phanmovie_executor.pipelines.latents import LatentTools, VideoLatentShape, VideoPatchifier

        shape = VideoLatentShape(batch=1, channels=128, frames=frames, height=height, width=width)
        return LatentTools(shape, VideoPatchifier(), fps=24.0, scale_factors=_scale())

    def test_reference_guide_uses_negative_offsets_and_is_clean(self):
        from phanmovie_executor.pipelines.msr.guide import MSRReferenceGuide

        tools = self._tools()
        state = tools.create_initial_state(torch.device("cpu"), torch.float32)
        guide = torch.randn(1, 128, 5, 2, 2)
        offset = -2
        item = MSRReferenceGuide(keyframes=guide, frame_idx=offset, strength=1.0, scale_factors=_scale())
        out = item.apply_to(state, tools)

        n = state.latent.shape[1]
        self.assertEqual(out.latent.shape[1], n + 5 * 2 * 2)
        # appended tokens carry the guide content and are not denoised
        torch.testing.assert_close(out.clean_latent[:, n:], guide.flatten(2).transpose(1, 2))
        self.assertTrue(torch.all(out.denoise_mask.tensor[:, n:] == 0.0))

        # first guide frame is causal: span [offset/24, (offset+1)/24)
        first = out.positions[0, 0, n]
        second = out.positions[0, 0, n + 4]  # 4 tokens per latent frame (2x2 grid)
        self.assertAlmostEqual(float(first[0]), offset / 24.0, places=5)
        self.assertAlmostEqual(float(first[1]), (offset + 1) / 24.0, places=5)
        self.assertAlmostEqual(float(second[0]), (offset + 1) / 24.0, places=5)

    def test_clear_conditioning_drops_reference_tokens(self):
        from phanmovie_executor.pipelines.msr.guide import MSRReferenceGuide

        tools = self._tools()
        state = tools.create_initial_state(torch.device("cpu"), torch.float32)
        guide = torch.zeros(1, 128, 5, 2, 2)
        out = MSRReferenceGuide(keyframes=guide, frame_idx=-1, strength=1.0, scale_factors=_scale()).apply_to(state, tools)
        cleared = tools.clear_conditioning(out)
        self.assertEqual(cleared.latent.shape, state.latent.shape)
        self.assertIsNone(cleared.keyframes_mask)

    def test_strength_keeps_attention_but_softens_content(self):
        from phanmovie_executor.pipelines.msr.guide import MSRReferenceGuide

        tools = self._tools()
        state = tools.create_initial_state(torch.device("cpu"), torch.float32)
        guide = torch.zeros(1, 128, 5, 2, 2)
        out = MSRReferenceGuide(keyframes=guide, frame_idx=-1, strength=0.5, scale_factors=_scale()).apply_to(state, tools)
        self.assertTrue(torch.allclose(out.denoise_mask.tensor[:, state.latent.shape[1] :], torch.tensor(0.5)))


class ResizeTests(unittest.TestCase):
    def test_background_covers_and_crops(self):
        img = torch.zeros(1, 3, 100, 400)  # wide
        out = resize_reference(img, 64, 64, is_background=True)
        self.assertEqual(tuple(out.shape), (1, 3, 64, 64))

    def test_large_same_family_reference_is_center_cropped(self):
        img = torch.zeros(1, 3, 512, 512)
        out = resize_reference(img, 128, 128, is_background=False)
        self.assertEqual(tuple(out.shape), (1, 3, 128, 128))

    def test_small_or_mismatched_reference_is_white_padded(self):
        img = torch.zeros(1, 3, 40, 80)  # smaller than target, portrait-ish
        out = resize_reference(img, 128, 128, is_background=False)
        self.assertEqual(tuple(out.shape), (1, 3, 128, 128))
        # the padding band above/below the subject stays white
        self.assertEqual(float(out[0, :, 0, 64].max()), 1.0)
        self.assertEqual(float(out[0, :, 64, 64].max()), 0.0)

    def test_mismatched_aspect_is_padded_not_cropped(self):
        img = torch.full((1, 3, 200, 100), -1.0)
        out = resize_reference(img, 128, 128, is_background=False)
        self.assertEqual(float(out[0, :, 0, 0].max()), 1.0)  # padding
        # subject occupies the middle columns
        self.assertEqual(float(out[0, :, 64, 64].max()), -1.0)


class AudioGuideTests(unittest.TestCase):
    def test_window_layout_matches_avref_contract(self):
        # 4 image slots, 5 s windows: last slot ends just before t=0
        self.assertEqual(
            audio_slot_window(slot_id=4, num_image_slots=4, slot_duration=5.0, end_margin=0.04),
            (-5.04, -0.04),
        )
        self.assertEqual(
            audio_slot_window(slot_id=2, num_image_slots=4, slot_duration=5.0, end_margin=0.04),
            (-15.04, -10.04),
        )

    def test_maximum_tokens_for_five_seconds(self):
        from phanmovie_executor.pipelines.latents import AudioPatchifier

        self.assertEqual(maximum_audio_tokens(AudioPatchifier(), 5.0), 125)

    def test_tokens_from_latent_shape(self):
        latent = torch.zeros(1, 8, 126, 16)
        self.assertEqual(audio_tokens_from_latent(latent).shape, (1, 126, 128))

    def test_audio_item_truncates_and_shifts_into_window(self):
        from phanmovie_executor.pipelines.latents import AudioPatchifier

        from phanmovie_executor.pipelines.msr.msr_lora import MSRMetadata, MSRLora, SlotEmbedding

        slot = SlotEmbedding(
            torch.ones(16), torch.zeros(4, 33), torch.zeros(4), torch.zeros(128, 4), torch.full((128,), 0.25)
        )
        msr = MSRLora(
            path="synthetic",
            image_slots=slot,
            audio_slots=slot,
            metadata=MSRMetadata(
                raw={
                    "reference_audio_slot_duration_seconds": "5.0",
                    "reference_audio_end_margin_seconds": "0.04",
                    "reference_audio_rope_layout": "absolute_image_slot_windows",
                    "reference_audio_sparse_slots": "true",
                }
            ),
        )
        self.assertTrue(msr.supports_audio_references)

        latent = torch.zeros(1, 8, 126, 16)
        item = build_audio_reference_item(
            slot_id=2,
            latent=latent,
            num_image_slots=4,
            msr=msr,
            patchifier=AudioPatchifier(),
        )
        # 126 tokens truncated to the 125-token window, embedding added
        self.assertEqual(tuple(item.patchified.shape), (1, 125, 128))
        self.assertTrue(torch.allclose(item.patchified, torch.full((1, 125, 128), 0.25)))
        # window ends at -10.04 s (slot 2 of 4, 5 s each)
        self.assertAlmostEqual(float(item.positions[0, 0, -1, 1]), -10.04, places=4)


class ValidationTests(unittest.TestCase):
    def test_slot_order_puts_background_last(self):
        refs = [
            ReferenceImage("/bg", True),
            ReferenceImage("/a"),
            ReferenceImage("/b"),
        ]
        self.assertEqual([r.path for r in slot_order(refs)], ["/a", "/b", "/bg"])

    def test_reference_limits(self):
        with self.assertRaises(ValueError):
            validate_reference_layout([])
        with self.assertRaises(ValueError):
            validate_reference_layout([ReferenceImage(f"/{i}") for i in range(MAX_SUBJECT_SLOTS + 1)])
        with self.assertRaises(ValueError):
            validate_reference_layout([ReferenceImage("/a", True), ReferenceImage("/b", True)])
        validate_reference_layout([ReferenceImage(f"/{i}") for i in range(MAX_SUBJECT_SLOTS)])

    def test_audio_requires_avref_and_matching_image(self):
        from phanmovie_executor.pipelines.msr.msr_lora import MSRMetadata, MSRLora, SlotEmbedding

        slot = SlotEmbedding(torch.ones(2), torch.zeros(1, 5), torch.zeros(1), torch.zeros(128, 1), torch.zeros(128))
        image_only = MSRLora("x", slot, None, MSRMetadata({}))
        with self.assertRaisesRegex(ValueError, "AVref"):
            validate_audio_layout([1], [ReferenceImage("/a")], image_only)

        other_layout = MSRLora(
            "x", slot, slot, MSRMetadata({"reference_audio_rope_layout": "independent_audio_slot_windows"})
        )
        with self.assertRaisesRegex(ValueError, "absolute_image_slot_windows"):
            validate_audio_layout([1], [ReferenceImage("/a")], other_layout)

        avref = MSRLora(
            "x",
            slot,
            slot,
            MSRMetadata(
                {
                    "reference_audio_rope_layout": "absolute_image_slot_windows",
                    "reference_audio_sparse_slots": "true",
                }
            ),
        )
        validate_audio_layout([1], [ReferenceImage("/a")], avref)
        with self.assertRaisesRegex(ValueError, "pic2"):
            validate_audio_layout([2], [ReferenceImage("/a")], avref)

    def test_token_estimate_uses_latent_grid(self):
        # 1536x1024 latent is 48x32; 33 frames -> 5 latent frames, 2 slots
        tokens = estimate_reference_tokens(2, 48, 32, _scale(), 33)
        self.assertEqual(tokens, 2 * 5 * 48 * 32)


class MSRLoraFileTests(unittest.TestCase):
    def _write(self, tensors, metadata, name="lora.safetensors"):
        path = os.path.join(self.tmpdir.name, name)
        save_file(tensors, path, metadata=metadata)
        return path

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    @staticmethod
    def _slot(prefix=""):
        return {
            f"{prefix}reference_slot_embedding.frequencies": torch.ones(16),
            f"{prefix}reference_slot_embedding.net.0.weight": torch.zeros(256, 33),
            f"{prefix}reference_slot_embedding.net.0.bias": torch.zeros(256),
            f"{prefix}reference_slot_embedding.net.2.weight": torch.zeros(128, 256),
            f"{prefix}reference_slot_embedding.net.2.bias": torch.zeros(128),
        }

    @staticmethod
    def _audio_slot(prefix=""):
        return {
            f"{prefix}reference_audio_slot_embedding.frequencies": torch.ones(16),
            f"{prefix}reference_audio_slot_embedding.net.0.weight": torch.zeros(256, 33),
            f"{prefix}reference_audio_slot_embedding.net.0.bias": torch.zeros(256),
            f"{prefix}reference_audio_slot_embedding.net.2.weight": torch.zeros(128, 256),
            f"{prefix}reference_audio_slot_embedding.net.2.bias": torch.zeros(128),
        }

    def test_reads_diffusion_model_prefixed_slots(self):
        from phanmovie_executor.pipelines.msr.msr_lora import load_msr_lora

        tensors = self._slot("diffusion_model.")
        tensors.update(self._audio_slot("diffusion_model."))
        tensors["diffusion_model.transformer_blocks.0.attn1.to_k.lora_A.weight"] = torch.zeros(4, 4)
        path = self._write(
            tensors,
            {
                "reference_audio_rope_layout": "absolute_image_slot_windows",
                "reference_audio_sparse_slots": "true",
                "reference_audio_slot_duration_seconds": "5.0",
                "reference_audio_end_margin_seconds": "0.04",
                "reference_frames": "33",
            },
        )
        msr = load_msr_lora(path)
        self.assertEqual(msr.image_slots.dim, 128)
        self.assertEqual(msr.audio_slots.dim, 128)
        self.assertTrue(msr.supports_audio_references)
        self.assertEqual(msr.metadata.reference_frames, 33)
        self.assertEqual(msr.metadata.slot_duration_seconds, 5.0)

    def test_plain_lora_is_rejected(self):
        from phanmovie_executor.pipelines.msr.msr_lora import MSRLoraError, load_msr_lora

        path = self._write(
            {"diffusion_model.transformer_blocks.0.attn1.to_k.lora_A.weight": torch.zeros(4, 4)}, {}
        )
        with self.assertRaises(MSRLoraError):
            load_msr_lora(path)

    def test_audio_layout_defaults_to_unsupported(self):
        from phanmovie_executor.pipelines.msr.msr_lora import load_msr_lora

        tensors = self._slot()
        tensors.update(self._audio_slot())
        # no rope-layout metadata: an audio-slot checkpoint on another convention
        path = self._write(tensors, {})
        msr = load_msr_lora(path)
        self.assertFalse(msr.supports_audio_references)


class SchemaTests(unittest.TestCase):
    def test_references_and_audio_pairing(self):
        from app.workflows.msr_two_stages import MSRParameters

        p = MSRParameters(
            prompt="p",
            reference_images=["/a.png", "/b.png"],
            background_image="/bg.png",
            audio_ref1="/a.wav",
            audio_ref2="/b.wav",
        )
        self.assertEqual(p.references(), [("/a.png", False), ("/b.png", False), ("/bg.png", True)])
        self.assertEqual(p.audio_slots(), {1: "/a.wav", 2: "/b.wav"})

    def test_image_field_is_first_subject(self):
        from app.workflows.msr_two_stages import MSRParameters

        p = MSRParameters(prompt="p", image="/a.png")
        self.assertEqual(p.references(), [("/a.png", False)])

    def test_invalid_layouts(self):
        from app.workflows.msr_two_stages import MSRParameters

        with self.assertRaises(Exception):
            MSRParameters(prompt="p")
        with self.assertRaises(Exception):
            MSRParameters(prompt="p", reference_images=["/a.png"], audio_ref2="/b.wav")
        with self.assertRaises(Exception):
            MSRParameters(prompt="p", reference_images=["/a.png"], reference_frames=31)
        with self.assertRaises(Exception):
            MSRParameters(prompt="p", reference_images=[f"/{i}" for i in range(5)])


class WorkflowRegistrationTests(unittest.TestCase):
    def test_msr_workflow_is_discovered_with_its_schema(self):
        from app.workflows import discover_workflows

        registry = discover_workflows()
        self.assertIn("msr_two_stages", registry)
        wf = registry["msr_two_stages"]
        self.assertEqual(wf.name, "msr_two_stages")
        self.assertTrue(wf.supports_i2v)
        self.assertIn("reference_images", wf.parameters_class.model_fields)

    def test_worker_routes_msr_to_the_in_process_pipeline(self):
        from phanmovie_executor.worker.cli_runner import build_argv, has_entrypoint, pipeline_module_for_workflow
        from phanmovie_executor.worker.messages import JobMessage

        self.assertTrue(has_entrypoint("msr_two_stages"))
        self.assertEqual(pipeline_module_for_workflow("msr_two_stages"), "phanmovie_executor.pipelines.msr.run")
        self.assertIsNone(pipeline_module_for_workflow("ti2vid_two_stages"))

        msg = JobMessage(
            job_id="vid_test",
            workflow_name="msr_two_stages",
            parameters={},
            output_dir="/tmp/out",
            work_dir="/tmp/work",
        )
        argv = build_argv(msg, settings_snapshot={}, request_path="/tmp/req.json")
        self.assertIn("phanmovie_executor.pipelines.msr.run", argv)
        self.assertIn("/tmp/out/vid_test.mp4", argv)


if __name__ == "__main__":
    unittest.main()
