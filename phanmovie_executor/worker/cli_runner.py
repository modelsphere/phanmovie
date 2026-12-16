"""Run executor workflow modules in a child process, releasing GPU memory after each job."""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
from typing import Any

from app.config import parse_lora_spec
from app.media import materialise_input
from phanmovie_executor.worker.messages import JobMessage

logger = logging.getLogger(__name__)


_CLI_ENTRYPOINTS: dict[str, str] = {
    "ti2vid_two_stages": "phanmovie_executor.pipelines.ti2vid",
    "dfr_high_quality": "phanmovie_executor.pipelines.dfr.run",
}

# Mapping from workflow name to a module whose ``main()`` drives the job from a
# JSON request file (``--request`` / ``--output-path``).
_PIPELINE_ENTRYPOINTS: dict[str, str] = {
    "msr_two_stages": "phanmovie_executor.pipelines.msr.run",
    "dfr_msr": "phanmovie_executor.pipelines.msr.run",
}


def cli_module_for_workflow(workflow_name: str) -> str:
    module = _CLI_ENTRYPOINTS.get(workflow_name)
    if module is None:
        raise ValueError(f"no CLI entrypoint registered for workflow {workflow_name!r}")
    return module


def pipeline_module_for_workflow(workflow_name: str) -> str | None:
    return _PIPELINE_ENTRYPOINTS.get(workflow_name)


def has_entrypoint(workflow_name: str) -> bool:
    return workflow_name in _CLI_ENTRYPOINTS or workflow_name in _PIPELINE_ENTRYPOINTS


# ---------------------------------------------------------------------------
# Upstream-CLI backend
# ---------------------------------------------------------------------------


def build_cli_argv(
    msg: JobMessage,
    *,
    settings_snapshot: dict[str, Any],
) -> list[str]:
    """Compose the literal argv for `python3 -m <module> ...` for one job."""
    entrypoint = cli_module_for_workflow(msg.workflow_name)
    if msg.workflow_name == "dfr_high_quality":
        return _build_dfr_argv(msg, entrypoint=entrypoint, settings_snapshot=settings_snapshot)
    return _build_ti2vid_argv(msg, entrypoint=entrypoint, settings_snapshot=settings_snapshot)


def _resolve_num_frames(params: dict[str, Any]) -> int | None:
    """Resolve the frame budget exactly like WorkflowParameters.resolve_num_frames.

    ``num_frames`` wins, else ``seconds * fps`` snapped up to the 8k+1 grid,
    else ``None`` (let the CLI's own default apply).
    """
    num_frames = params.get("num_frames")
    seconds = params.get("seconds")
    fps = params.get("fps") or 24
    if num_frames is None and seconds:
        exact = max(9, round(float(seconds) * fps))
        num_frames = ((exact - 1) // 8) * 8 + 1
        if num_frames < exact:
            num_frames += 8
    return num_frames


def last_image_frame_index(num_frames: int) -> int:
    """Map an end-image binding onto the causal 8k+1 video timeline.

    Replacement must start a latent:
    frame 0, or 1+8*k. For 121 frames the last latent starts at 113 and
    covers pixels 113..120; replacing at 120 is invalid.
    """
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 9 or (num_frames - 1) % 8:
        raise ValueError("last_image requires num_frames on the 8k+1 grid, at least 9")
    return num_frames - 8


def _build_ti2vid_argv(
    msg: JobMessage,
    *,
    entrypoint: str,
    settings_snapshot: dict[str, Any],
) -> list[str]:
    params = msg.parameters

    # Map our snake_case workflow params onto the upstream CLI's flags.
    height = params["height"]
    width = params["width"]
    num_frames = _resolve_num_frames(params)
    fps = params.get("fps") or 24

    out_path = os.path.join(msg.output_dir, f"{msg.job_id}.mp4")

    argv = [
        sys.executable, "-m", entrypoint,
        "--transformer-path", settings_snapshot["transformer_path"],
        "--text-encoder-path", settings_snapshot["text_encoder_path"],
        "--video-vae-path", settings_snapshot["video_vae_path"],
        "--audio-vae-path", settings_snapshot["audio_vae_path"],
    ]
    if settings_snapshot.get("duration_head_path"):
        argv += ["--duration-head-path", settings_snapshot["duration_head_path"]]
    if settings_snapshot.get("distilled_lora_path"):
        argv += [
            "--distilled-lora",
            settings_snapshot["distilled_lora_path"],
            str(settings_snapshot.get("distilled_lora_strength", 0.8)),
        ]
    argv += _style_lora_argv(settings_snapshot)
    if settings_snapshot.get("spatial_upsampler_path"):
        argv += ["--spatial-upsampler-path", settings_snapshot["spatial_upsampler_path"]]

    argv += ["--height", str(height), "--width", str(width)]
    if num_frames is not None:
        argv += ["--num-frames", str(num_frames)]
    argv += ["--frame-rate", str(int(round(fps)))]

    if params.get("seed") is not None:
        argv += ["--seed", str(int(params["seed"]))]

    if params.get("image"):
        # --image PATH FRAME_IDX STRENGTH
        argv += ["--image", params["image"], "0", str(float(params.get("image_strength") or 1.0))]
    if params.get("last_image"):
        if num_frames is None:
            raise ValueError("last_image requires an explicit duration (seconds or num_frames)")
        index = last_image_frame_index(num_frames)
        last_strength = params.get("last_image_strength")
        strength = float(0.7 if last_strength is None else last_strength)
        argv += [
            "--image", params["last_image"], str(index), str(strength), "replace",
        ]
        logger.info("[FLI] ending image: binding=%s conditioning_pixel=%d final_pixel=%d "
                    "num_frames=%d fps=%s strength=%s", "replace", index, num_frames - 1,
                    num_frames, fps, strength)

    if params.get("negative_prompt"):
        argv += ["--negative-prompt", params["negative_prompt"]]
    if params.get("enhance_prompt"):
        argv += ["--enhance-prompt"]
    if params.get("num_inference_steps"):
        argv += ["--num-inference-steps", str(int(params["num_inference_steps"]))]

    # Guider overrides (optional)
    if params.get("video_cfg") is not None:
        argv += ["--video-cfg-guidance-scale", str(float(params["video_cfg"]))]
    if params.get("video_stg") is not None:
        argv += ["--video-stg-guidance-scale", str(float(params["video_stg"]))]
    if params.get("video_rescale") is not None:
        argv += ["--video-rescale-scale", str(float(params["video_rescale"]))]
    if params.get("audio_cfg") is not None:
        argv += ["--audio-cfg-guidance-scale", str(float(params["audio_cfg"]))]
    if params.get("audio_stg") is not None:
        argv += ["--audio-stg-guidance-scale", str(float(params["audio_stg"]))]
    if params.get("audio_rescale") is not None:
        argv += ["--audio-rescale-scale", str(float(params["audio_rescale"]))]

    argv += ["--output-path", out_path, "--prompt", params["prompt"]]
    return argv


def style_lora_entries(settings_snapshot: dict[str, Any]) -> list[tuple[str, float]]:
    """``style_lora_path`` spec (``/a:0.5,/b:0.7``) -> ``[(path, strength), ...]``."""
    return parse_lora_spec(
        settings_snapshot.get("style_lora_path"),
        float(settings_snapshot.get("style_lora_strength", 1.0)),
    )


def _style_lora_argv(settings_snapshot: dict[str, Any]) -> list[str]:
    """One repeatable ``--lora PATH STRENGTH`` per configured style LoRA."""
    argv: list[str] = []
    for path, strength in style_lora_entries(settings_snapshot):
        argv += ["--lora", path, str(strength)]
    return argv


def _build_dfr_argv(
    msg: JobMessage,
    *,
    entrypoint: str,
    settings_snapshot: dict[str, Any],
) -> list[str]:
    """argv for ``phanmovie_executor.pipelines.dfr.run``.

    DFR's distilled parser deliberately rejects the dev-mode flags used by
    ``ti2vid_two_stages`` (``--distilled-lora``, ``--negative-prompt``, guider
    scales, ``--num-inference-steps``) and requires ``--detailing-lora``
    instead. The style LoRA is mounted through the generic repeatable
    ``--lora`` flag, which DFR applies to both its base and detailing stages.
    """
    params = msg.parameters
    height = params["height"]
    width = params["width"]
    num_frames = _resolve_num_frames(params)
    fps = params.get("fps") or 24
    temporal_upscalings = int(params.get("temporal_upscalings") or 0)
    out_path = os.path.join(msg.output_dir, f"{msg.job_id}.mp4")

    # Both are required by DFR's parser (``--spatial-upsampler-path``,
    # ``--detailing-lora``); fail with an actionable message rather than
    # passing "None" through to argparse.
    spatial_upsampler_path = settings_snapshot.get("spatial_upsampler_path")
    if not spatial_upsampler_path:
        raise ValueError(
            "dfr_high_quality requires a spatial upsampler (PHANMOVIE_SPATIAL_UPSAMPLER)"
        )
    detailing_lora_path = settings_snapshot.get("dfr_detailing_lora_path")
    if not detailing_lora_path:
        raise ValueError(
            "dfr_high_quality requires the detailing LoRA (PHANMOVIE_DFR_DETAILING_LORA)"
        )

    argv = [
        sys.executable, "-m", entrypoint,
        "--transformer-path", settings_snapshot["dfr_transformer_path"],
        "--text-encoder-path", settings_snapshot["text_encoder_path"],
        "--video-vae-path", settings_snapshot["video_vae_path"],
        "--audio-vae-path", settings_snapshot["audio_vae_path"],
        "--spatial-upsampler-path", spatial_upsampler_path,
        "--detailing-lora", detailing_lora_path,
    ]
    if settings_snapshot.get("duration_head_path"):
        argv += ["--duration-head-path", settings_snapshot["duration_head_path"]]
    # User LoRAs (the server-configured style LoRA) land on both DFR stages.
    argv += _style_lora_argv(settings_snapshot)

    argv += ["--height", str(height), "--width", str(width)]
    if num_frames is not None:
        argv += ["--num-frames", str(num_frames)]
    argv += ["--frame-rate", str(int(round(fps)))]

    if params.get("seed") is not None:
        argv += ["--seed", str(int(params["seed"]))]

    # DFR's own demo pins first-frame conditioning with the ``replace`` binding.
    if params.get("image"):
        argv += [
            "--image", params["image"], "0",
            str(float(params.get("image_strength") or 1.0)), "replace",
        ]

    argv += [
        "--spatial-upscalings", str(int(params.get("spatial_upscalings") or 1)),
        "--temporal-upscalings", str(temporal_upscalings),
    ]
    if temporal_upscalings:
        temporal_path = settings_snapshot.get("temporal_upsampler_path")
        if not temporal_path:
            raise ValueError(
                "temporal_upscalings > 0 requires a temporal upsampler "
                "(PHANMOVIE_TEMPORAL_UPSAMPLER)"
            )
        argv += ["--temporal-upsampler-path", temporal_path]

    argv += ["--output-path", out_path, "--prompt", params["prompt"]]
    return argv


# ---------------------------------------------------------------------------
# In-process pipeline backend
# ---------------------------------------------------------------------------


def build_pipeline_payload(
    msg: JobMessage,
    *,
    settings_snapshot: dict[str, Any],
) -> dict[str, Any] | None:
    """Build the JSON request an ``phanmovie_executor.pipelines.*`` entry point expects.

    Returns ``None`` for workflows that use the upstream-CLI backend.
    """
    module = pipeline_module_for_workflow(msg.workflow_name)
    if module is None:
        return None

    params = msg.parameters
    if msg.workflow_name in {"msr_two_stages", "dfr_msr"}:
        return _msr_payload(params, msg=msg, settings_snapshot=settings_snapshot)
    raise ValueError(f"no payload builder for pipeline workflow {msg.workflow_name!r}")


def _msr_payload(
    params: dict[str, Any],
    *,
    msg: JobMessage,
    settings_snapshot: dict[str, Any],
) -> dict[str, Any]:
    def local(path: str) -> str:
        return materialise_input(path, msg.work_dir)

    references = [[local(p), False] for p in params.get("reference_images") or []]
    if params.get("background_image"):
        references.append([local(params["background_image"]), True])
    audio_paths = [
        [slot, local(path)]
        for slot, path in ((1, params.get("audio_ref1")), (2, params.get("audio_ref2")))
        if path
    ]
    return {
        "workflow": msg.workflow_name,
        "job_id": msg.job_id,
        "parameters": params,
        "references": references,
        "audio_paths": audio_paths,
        "settings": settings_snapshot,
        #: The GPU child drops ``stage.json`` files here so the supervisor can
        #: mirror pipeline progress onto the job status API. See
        #: ``phanmovie_executor.pipelines.msr.run._write_stage``.
        "work_dir": msg.work_dir,
    }


# ---------------------------------------------------------------------------
# Spawning
# ---------------------------------------------------------------------------


def build_argv(
    msg: JobMessage,
    *,
    settings_snapshot: dict[str, Any],
    request_path: str | None = None,
) -> list[str]:
    """Pick the backend for ``msg`` and return the child argv."""
    if pipeline_module_for_workflow(msg.workflow_name) is not None:
        if request_path is None:
            raise ValueError("pipeline workflows need a --request file")
        return [
            sys.executable, "-m", pipeline_module_for_workflow(msg.workflow_name),
            "--request", request_path,
            "--output-path", os.path.join(msg.output_dir, f"{msg.job_id}.mp4"),
        ]
    return build_cli_argv(msg, settings_snapshot=settings_snapshot)


def settings_for_job(msg: JobMessage, settings_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Apply a public style key to a private per-job settings copy."""
    selected = msg.parameters.get("style_lora_key")
    snapshot = dict(settings_snapshot)
    if selected is not None:
        choices = snapshot.get("style_lora_map", {})
        if selected and selected not in choices:
            raise ValueError(f"unknown style LoRA key: {selected}")
        snapshot["style_lora_path"] = choices[selected] if selected else ""
    return snapshot


def run_job_cli(
    msg: JobMessage,
    *,
    settings_snapshot: dict[str, Any],
    log_path: str,
    extra_env: dict[str, str] | None = None,
) -> int:
    """Spawn the child, stream its output to a log file, wait for exit."""
    settings_snapshot = settings_for_job(msg, settings_snapshot)
    request_path = None
    if pipeline_module_for_workflow(msg.workflow_name) is not None:
        payload = build_pipeline_payload(msg, settings_snapshot=settings_snapshot)
        os.makedirs(msg.work_dir, exist_ok=True)
        request_path = os.path.join(msg.work_dir, "request.json")
        with open(request_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, default=str)

    argv = build_argv(msg, settings_snapshot=settings_snapshot, request_path=request_path)
    env = _child_env(extra_env)

    logger.info("job %s: %s", msg.job_id, shlex.join(argv))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", buffering=1, encoding="utf-8") as logf:
        logf.write(f"$ {shlex.join(argv)}\n")
        logf.flush()
        proc = subprocess.Popen(
            argv,
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
        )
        rc = proc.wait()
    logger.info("job %s: exited rc=%s", msg.job_id, rc)
    return rc


def _child_env(extra_env: dict[str, str] | None) -> dict[str, str]:
    env = dict(os.environ)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parts = env["PYTHONPATH"].split(os.pathsep) if env.get("PYTHONPATH") else []
    if project_root not in parts:
        parts.insert(0, project_root)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if extra_env:
        env.update(extra_env)
    return env


def main() -> None:
    """stdin-pipe driver: parent feeds us a pickled JobMessage, we run it, exit."""
    import argparse
    import pickle

    parser = argparse.ArgumentParser()
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--extra-env", default="{}")
    args = parser.parse_args()

    payload = pickle.loads(sys.stdin.buffer.read())
    msg: JobMessage = payload["msg"]
    settings_snapshot = payload["settings"]

    extra_env = json.loads(args.extra_env)

    rc = run_job_cli(msg, settings_snapshot=settings_snapshot, log_path=args.log_path,
                     extra_env=extra_env)
    # surface final result on stdout (machine-readable) for the parent
    sys.stdout.write(f"JOB_DONE rc={rc}\n")
    sys.stdout.flush()
    sys.exit(0 if rc == 0 else 1)


if __name__ == "__main__":
    main()
