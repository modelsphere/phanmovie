"""Phanmovie inference API checks with CPU tensors and stubbed model execution."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless


@skipUnless(
    all(find_spec(module) is not None for module in ("torch", "triton", "safetensors", "av")),
    "executor tensor and media dependencies are required",
)
class LTX160PipelineTests(TestCase):
    def test_native_cuda_decoder_norm_preserves_rows_across_chunks(self):
        import torch
        from phanmovie_executor.models import neighborhood

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA RMSNorm")
        x = torch.randn(2, 17, 64, dtype=torch.bfloat16, device="cuda")
        layer = torch.nn.RMSNorm(64, eps=1e-6, dtype=x.dtype, device=x.device)
        expected = layer(x)
        with mock.patch.object(neighborhood, "MAX_RMS_NORM_ROWS", 8), \
                mock.patch.object(layer, "forward", wraps=layer.forward) as forward:
            actual = neighborhood.decoder_norm(x, layer, False)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual([call.args[0].shape[0] for call in forward.call_args_list], [8, 8, 8, 8, 2])

    def test_decoder_attention_splits_large_slabs_with_global_halo_coordinates(self):
        import torch
        from phanmovie_executor.models import video_decoder as decoder

        attention = decoder.DecoderAttention(8, 8, (3, 3, 3))
        streams = [torch.randn(1, frames, 2, 17, 8) for frames in (3, 1)]
        bytes_per_column = sum(x.numel() * x.element_size() // 17 for x in streams)
        left_edges = []

        def project(pieces, times, planes, deterministic, left):
            left_edges.append(left)
            cols = torch.arange(left, left + 5).clamp(0, 16)
            for x, piece in zip(streams, pieces, strict=True):
                self.assertTrue(torch.equal(piece, x.index_select(3, cols)))
            return pieces

        with mock.patch.object(decoder, "MAX_ATTENTION_SLAB_BYTES", 5 * bytes_per_column), \
                mock.patch.object(attention, "project", side_effect=project):
            result = attention(streams, None, None, False)
        self.assertEqual(left_edges, [-1, 2, 5, 8, 11, 14])
        for x, actual in zip(streams, result, strict=True):
            self.assertTrue(torch.equal(x, actual))

    def test_prompt_encoder_loads_gemma_then_projection_for_each_request(self):
        import weakref

        import torch
        from phanmovie_executor.pipelines import prompts

        device = torch.device("cuda:0")
        paths = mock.Mock()
        encoder = prompts.prompt_encoder(paths, torch.bfloat16, device, offload_mode="cpu")
        events = []
        modules = []

        class Gemma:
            def encode(self, texts):
                return [(text, "mask") for text in texts]

        class Projection:
            def process_hidden_states(self, state, mask):
                return state

        def load_gemma(*args, **kwargs):
            self.assertTrue(kwargs["offload"])
            self.assertEqual(args[-1], device)
            self.assertTrue(all(ref() is None for ref in modules))
            model = Gemma()
            model.forward = model.encode  # Match Accelerate's module/forward cycle.
            modules.append(weakref.ref(model))
            events.append("gemma")
            return model

        def load_projection(*args):
            self.assertIsNone(modules[-1]())
            model = Projection()
            modules.append(weakref.ref(model))
            events.append("projection")
            return model

        with mock.patch.object(torch.cuda, "device"), mock.patch.object(torch.cuda, "empty_cache") as trim, \
                mock.patch.object(prompts.CaptionEncoder, "load", side_effect=load_gemma), \
                mock.patch.object(prompts.CaptionProjection, "load", side_effect=load_projection):
            for prompt in ("first", "second"):
                self.assertEqual(encoder([prompt, "noise"]), [prompt, "noise"])
                self.assertTrue(all(ref() is None for ref in modules))
            with self.assertRaisesRegex(ValueError, "requires --prompt-enhancer-gemma-root"):
                encoder(["first"], enhance_first_prompt=True)
        self.assertEqual(events, ["gemma", "projection"] * 2)
        self.assertEqual(trim.call_count, 2)

    def test_resident_denoise_uses_modality_contexts_and_keeps_frozen_audio_clean(self):
        import torch
        from phanmovie_executor.pipelines.geometry import VIDEO_SCALE as VIDEO_SCALE_FACTORS
        from phanmovie_executor.pipelines.guidance import GuidedDenoiser, SimpleDenoiser

        from phanmovie_executor.pipelines.resident_two_stages import _run_denoise

        stage = mock.Mock(video_scale_factors=VIDEO_SCALE_FACTORS)
        video_context, audio_context = torch.ones(1, 2, 4), torch.zeros(1, 2, 4)
        options = dict(
            width=128, height=64, frames=9, fps=24, device=torch.device("cpu"), dtype=torch.float32,
            video_context=video_context, audio_context=audio_context, conditionings=[], noise_scale=0.5,
        )
        _run_denoise(stage, denoiser=GuidedDenoiser(), **options)
        initial = stage.call_args.kwargs["modalities"]
        expected_shape = (1, 128, 2, 2, 4)
        self.assertEqual(initial.video.latent.shape, expected_shape)
        self.assertIs(initial.video.context, video_context)
        self.assertIs(initial.audio.context, audio_context)
        self.assertEqual(initial.audio.noise_scale, 0.5)

        _run_denoise(
            stage, denoiser=SimpleDenoiser(), video_latent=initial.video.latent,
            audio_latent=initial.audio.latent, freeze_audio=True, **options,
        )
        refined = stage.call_args.kwargs["modalities"]
        self.assertIs(refined.audio.latent, initial.audio.latent)
        self.assertIs(refined.audio.context, audio_context)
        self.assertTrue(refined.audio.frozen)
        self.assertEqual(refined.audio.noise_scale, 0.0)

    def test_msr_consumes_v160_chunks_and_decodes_video_lazily(self):
        import torch
        from phanmovie_executor.pipelines.guidance import MultiModalGuiderParams
        from phanmovie_executor.models.audio import Audio
        from phanmovie_executor.pipelines.geometry import VIDEO_SCALE as VIDEO_SCALE_FACTORS
        from phanmovie_executor.pipelines.guidance import GuidedDenoiser

        from phanmovie_executor.pipelines.msr.guide import ReferenceImage
        from phanmovie_executor.pipelines.msr.pipeline import MSRRequest, MSRTwoStagesPipeline

        pipeline = object.__new__(MSRTwoStagesPipeline)
        pipeline.device = torch.device("cpu")
        pipeline.dtype = torch.float32
        pipeline.msr = None
        pipeline.video_scale_factors = VIDEO_SCALE_FACTORS
        pipeline.duration_predictor = None
        positive = SimpleNamespace(video_encoding=torch.ones(1, 2, 4), audio_encoding=torch.ones(1, 2, 4))
        negative = SimpleNamespace(video_encoding=torch.zeros(1, 2, 4), audio_encoding=torch.zeros(1, 2, 4))
        pipeline.prompt_encoder = mock.Mock(return_value=(positive, negative))
        pipeline._video_conditionings = lambda request: lambda chunk: []
        pipeline._log_guide_budget = mock.Mock()

        def denoise(*, modalities, **kwargs):
            return (
                SimpleNamespace(latent=modalities.video.latent, generated_keyframes=None),
                SimpleNamespace(latent=modalities.audio.latent),
            )

        pipeline.stage_1 = mock.Mock(side_effect=denoise)
        pipeline.stage_2 = mock.Mock(side_effect=denoise)
        pipeline.upsampler = lambda video: video.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)
        pipeline.audio_decoder = mock.Mock(return_value=Audio(torch.zeros(2, 1000), sampling_rate=2400))
        decoded = []

        def video_tiles():
            for count in (4, 5):
                decoded.append(count)
                yield torch.zeros(count, 16, 16, 3)

        pipeline.video_decoder = mock.Mock(return_value=video_tiles(), checkpoint_path="dummy.safetensors")
        stages = []
        request = MSRRequest(
            prompt="A cat", negative_prompt="", references=[ReferenceImage(path="example.png")], audio_paths=[],
            height=256, width=256, num_frames=9, fps=24, seed=42, num_inference_steps=3,
            video_guidance=MultiModalGuiderParams(cfg_scale=3), audio_guidance=MultiModalGuiderParams(cfg_scale=7),
            stage_2_sigmas=[0.9, 0.0], reference_frames=25, reference_strength=1, callback=stages.append,
        )

        with mock.patch("phanmovie_executor.pipelines.tiling.ensure_tiling_config", autospec=True,
                        return_value=mock.sentinel.tiling):
            output = pipeline(request)
        stage_1 = pipeline.stage_1.call_args.kwargs
        self.assertIsInstance(stage_1["denoiser"], GuidedDenoiser)
        self.assertIs(stage_1["denoiser"].video_guider.negative_context, negative.video_encoding)
        self.assertIs(stage_1["modalities"].video.context, positive.video_encoding)
        self.assertIs(pipeline.stage_2.call_args.kwargs["modalities"].audio.context, positive.audio_encoding)
        self.assertEqual(stages, ["stage_1", "stage_2", "decode"])
        self.assertEqual(output.audio.waveform.shape[-1], 900)
        self.assertEqual(output.num_frames, 9)
        self.assertIs(output.tiling_config, mock.sentinel.tiling)
        self.assertEqual(decoded, [])
        self.assertEqual([video.shape[0] for video in output.video], [4, 5])
