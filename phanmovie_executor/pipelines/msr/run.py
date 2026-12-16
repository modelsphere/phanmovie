"""One-shot MSR generation entry point.

Run inside the GPU child process as::

    python3 -m phanmovie_executor.pipelines.msr.run --request <request.json> --output-path <out.mp4>

``request.json`` is written by the CLI runner and contains the validated MSR
parameters plus the resolved model paths. The child exits after writing the MP4.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import time
from typing import Any

logger = logging.getLogger("phanmovie_executor.pipelines.msr")


def _write_stage(work_dir: str):
    """Return a callback that mirrors stage transitions into ``<work_dir>/stage.json``.

    The supervisor polls this file from the parent process to expose
    fine-grained pipeline progress on ``GET /api/v3/contents/generations/tasks/<id>``. The file is
    replaced atomically (``tmp`` + rename) so a concurrent reader never sees a
    torn write.
    """
    os.makedirs(work_dir, exist_ok=True)
    stage_path = os.path.join(work_dir, "stage.json")

    def cb(stage: str) -> None:
        tmp = stage_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"stage": stage, "ts": time.time()}, fh)
        os.replace(tmp, stage_path)

    return cb


def _configure_logging() -> None:
    logging.basicConfig(
        level=os.environ.get("PHANMOVIE_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )


def _guider_params(
    *,
    video_cfg: float,
    video_stg: float,
    video_rescale: float,
    audio_cfg: float,
    audio_stg: float,
    audio_rescale: float,
) -> tuple[Any, Any]:
    """Build the stage-1 guider pair.

    The MSR recipes sample with plain dual CFG (video cfg 3, audio cfg 7 in the
    dev two-stage workflow) and no STG / modality / rescale terms, so those
    three axes stay off: each extra term costs another full transformer pass
    and pulls the result away from the recipe.
    """
    from phanmovie_executor.pipelines.guidance import MultiModalGuiderParams

    video = MultiModalGuiderParams(
        cfg_scale=video_cfg,
        stg_scale=video_stg,
        rescale_scale=video_rescale,
        modality_scale=1.0,
        skip_step=0,
        stg_blocks=[],
    )
    audio = MultiModalGuiderParams(
        cfg_scale=audio_cfg,
        stg_scale=audio_stg,
        rescale_scale=audio_rescale,
        modality_scale=1.0,
        skip_step=0,
        stg_blocks=[],
    )
    return video, audio


def _param_float(params: dict[str, Any], key: str, default: float) -> float:
    value = params.get(key)
    return float(default if value is None else value)


def _random_seed() -> int:
    import secrets

    return secrets.randbelow(2**31 - 1)


def build_request(payload: dict[str, Any], settings: dict[str, Any]) -> Any:
    """Turn the JSON payload into an :class:`MSRRequest` (+ its resolved paths)."""
    from phanmovie_executor.pipelines.msr.guide import ReferenceImage
    from phanmovie_executor.pipelines.msr.pipeline import MSRRequest
    from app.workflows.base import resolve_frame_budget

    params = payload["parameters"]
    fps = float(params.get("fps") or 24.0)

    video, audio = _guider_params(
        video_cfg=_param_float(params, "video_cfg", 3.0),
        video_stg=_param_float(params, "video_stg", 0.0),
        video_rescale=_param_float(params, "video_rescale", 0.0),
        audio_cfg=_param_float(params, "audio_cfg", 7.0),
        audio_stg=_param_float(params, "audio_stg", 0.0),
        audio_rescale=_param_float(params, "audio_rescale", 0.0),
    )
    num_inference_steps = int(
        params.get("num_inference_steps") or settings["num_inference_steps"]
    )
    references = [
        ReferenceImage(path=path, is_background=is_bg)
        for path, is_bg in payload["references"]
    ]
    audio_paths = [(int(slot), path) for slot, path in payload["audio_paths"]]
    seed = params.get("seed")
    reference_frames = params.get("reference_frames") or settings["reference_frames"]
    num_frames = resolve_frame_budget(
        params.get("num_frames"), params.get("seconds"), fps
    )

    request = MSRRequest(
        prompt=params["prompt"],
        negative_prompt=params.get("negative_prompt") or "",
        references=references,
        audio_paths=audio_paths,
        height=int(params["height"]),
        width=int(params["width"]),
        num_frames=num_frames,
        fps=fps,
        seed=int(seed if seed is not None else _random_seed()),
        num_inference_steps=num_inference_steps,
        video_guidance=video,
        audio_guidance=audio,
        stage_2_sigmas=settings["stage_2_sigmas"],
        reference_frames=int(reference_frames),
        reference_strength=float(params.get("reference_strength", 1.0)),
        audio_reference_strength=float(params.get("audio_reference_strength", 1.0)),
        enhance_prompt=bool(params.get("enhance_prompt", False)),
    )
    return request


def resolve_msr_stage_2(parameters: dict[str, Any], settings: dict[str, Any]) -> float:
    """Request override > server snapshot > backward-compatible disabled default."""
    value = parameters.get("msr_stage_2")
    if value is None:
        value = settings.get("dfr_msr_stage_2", 0.0)
    from app.config import parse_unit_strength

    return parse_unit_strength(value, "msr_stage_2")


def _generate_and_encode(pipeline: Any, request: Any, output_path: str) -> Any:
    """Keep lazy VAE decoding inside inference mode until the writer drains it.

    Decorating the pipeline alone is insufficient: PipelineOutput.video is an
    iterator whose decoder kernels run later, from inside encode_video(). This
    boundary applies to both MSR and DFR+MSR, including every yielded chunk.
    """
    import torch

    from phanmovie_executor.pipelines.tiling import get_video_chunks_number
    from phanmovie_executor.pipelines.media_output import encode_video

    with torch.inference_mode():
        result = pipeline(request)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        encode_video(
            video=result.video,
            fps=int(round(request.fps)),
            audio=result.audio,
            output_path=output_path,
            video_chunks_number=get_video_chunks_number(result.num_frames, result.tiling_config),
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LTX-2.5 MSR two-stage generation")
    parser.add_argument("--request", required=True, help="JSON request file")
    parser.add_argument("--output-path", required=True, help="destination mp4")
    args = parser.parse_args(argv)

    _configure_logging()
    with open(args.request, encoding="utf-8") as fh:
        payload = json.load(fh)
    settings = payload["settings"]
    workflow = payload.get("workflow", "msr_two_stages")
    stage_2 = 0.0
    if workflow == "dfr_msr":
        from app.workflows.dfr_msr import DFRMSRParameters

        DFRMSRParameters.model_validate(payload["parameters"])
        stage_2 = resolve_msr_stage_2(payload["parameters"], settings)
    pipeline = build_pipeline(workflow, settings, stage_2)
    generate(pipeline, payload, args.output_path)
    return 0


def build_pipeline(workflow, settings, msr_stage_2):
    from phanmovie_executor.pipelines.options import Adapter, ModelPaths

    import torch

    from phanmovie_executor.pipelines.msr.msr_lora import load_msr_lora
    from phanmovie_executor.pipelines.msr.pipeline import MSRTwoStagesPipeline

    is_dfr = workflow == "dfr_msr"
    if is_dfr:
        for key in ("dfr_transformer_path", "dfr_detailing_lora_path", "spatial_upsampler_path", "msr_lora_path"):
            if not settings.get(key):
                raise ValueError(f"dfr_msr requires {key}")
    paths = dict(settings["model_paths"])
    if is_dfr:
        paths["transformer_path"] = settings["dfr_transformer_path"]
    model_paths = ModelPaths(
        transformer_path=paths["transformer_path"],
        text_encoder_path=paths["text_encoder_path"],
        video_vae_path=paths["video_vae_path"],
        audio_vae_path=paths["audio_vae_path"],
        duration_head_path=paths.get("duration_head_path"),
    )
    device = torch.device("cuda", torch.cuda.current_device())

    msr = load_msr_lora(settings["msr_lora_path"])
    # The style LoRA is opted into by merely being configured, exactly as in
    # ``ti2vid_two_stages``: stage 1 and stage 2 both fuse style first, then MSR.
    # Multiple style LoRAs (``/a:0.5,/b:0.7``) are fused in the order given.
    from phanmovie_executor.worker.cli_runner import style_lora_entries

    style_loras: list[Any] = [
        Adapter(path, strength)
        for path, strength in style_lora_entries(settings)
    ]
    task_loras = [
        Adapter(
            settings["msr_lora_path"],
            float(settings["msr_lora_strength"]),
        )
    ]
    if is_dfr:
        from phanmovie_executor.pipelines.dfr_msr.pipeline import DFRMSRPipeline

        logger.info("[DFR+MSR] stage-2 reference conditioning strength: %.3f",
                    msr_stage_2)
        pipeline = DFRMSRPipeline(
            model_paths=model_paths, msr=msr, loras=task_loras,
            style_lora=style_loras,
            detailing_lora=[Adapter(
                settings["dfr_detailing_lora_path"], 0.5,
            )],
            spatial_upsampler_path=settings["spatial_upsampler_path"],
            device=device,
            offload_mode=settings.get("offload_mode", "none"),
            alloc_trim_strategy=settings.get("alloc_trim", "trim"),
            msr_stage_2=msr_stage_2,
        )
    else:
        distilled = [
            Adapter(
                paths["distilled_lora_path"],
                float(settings.get("msr_distilled_lora_strength", 1.0)),
                )
        ]

        pipeline = MSRTwoStagesPipeline(
            model_paths=model_paths,
            msr=msr,
            loras=task_loras,
            style_lora=style_loras,
            distilled_lora=distilled,
            spatial_upsampler_path=paths["spatial_upsampler_path"],
            device=device,
            offload_mode=settings.get("offload_mode", "none"),
            alloc_trim_strategy=settings.get("alloc_trim", "trim"),
        )

    return pipeline


def generate(pipeline, payload, output_path):
    settings = payload["settings"]
    if not pipeline.msr.supports_audio_references and payload["audio_paths"]:
        raise SystemExit(
            "audio references were requested but "
            f"{settings['msr_lora_path']} is not an AVref checkpoint"
        )

    request = build_request(payload, settings)
    work_dir = payload.get("work_dir")
    if work_dir:
        # Only install the status-file callback when the parent told us where to
        # put it; ad-hoc runs (CLI usage, unit tests) skip the extra I/O.
        request = dataclasses.replace(request, callback=_write_stage(work_dir))
    result = _generate_and_encode(pipeline, request, output_path)
    logger.info("wrote %s (%d frames @ %.1f fps)", output_path, result.num_frames, request.fps)


if __name__ == "__main__":
    sys.exit(main())
