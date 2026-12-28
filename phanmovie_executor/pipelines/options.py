"""Command line shared by the split-weight Dev and DFR executors."""

import argparse
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from app.workflows.base import AutoDuration
from .images import ImageInput, ImageBinding


@dataclass(frozen=True)
class ModelPaths:
    transformer_path: str
    text_encoder_path: str
    video_vae_path: str
    audio_vae_path: str
    duration_head_path: str | None = None

    def transformer(self):
        return self.transformer_path

    def text_encoder(self):
        return self.text_encoder_path

    def audio_vae(self):
        return self.audio_vae_path

    def video_vae(self):
        return self.video_vae_path


@dataclass(frozen=True)
class Adapter:
    path: str
    strength: float


def resolve_existing_path(value):
    p = Path(value).expanduser()
    if not p.exists():
        raise argparse.ArgumentTypeError(f"Path does not exist: {p}")
    return str(p.resolve())


class LoraAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if not 1 <= len(values) <= 2:
            raise argparse.ArgumentError(self, "expected PATH [STRENGTH]")
        try:
            weight = float(values[1]) if len(values) > 1 else 1.0
            if not isfinite(weight):
                raise ValueError("LoRA strength must be finite")
            adapter = Adapter(resolve_existing_path(values[0]), weight)
        except (ValueError, argparse.ArgumentTypeError) as e:
            raise argparse.ArgumentError(self, str(e)) from e
        setattr(
            namespace,
            self.dest,
            [*(getattr(namespace, self.dest, None) or []), adapter],
        )


class ImageAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if not 3 <= len(values) <= 5:
            raise argparse.ArgumentError(
                self, "expected PATH FRAME STRENGTH [BINDING] [CRF]"
            )
        try:
            path = resolve_existing_path(values[0])
            frame = int(values[1])
            strength = float(values[2])
            tail = list(values[3:])
            mode = (
                tail.pop(0)
                if tail and tail[0] in ("replace", "guide", "auto")
                else "auto"
            )
            crf = int(tail.pop(0)) if tail else None
            if (
                tail
                or frame < 0
                or not 0 <= strength <= 1
                or (crf is not None and not 0 <= crf <= 51)
            ):
                raise ValueError("Invalid reference frame, strength, binding or CRF")
            if mode == "auto":
                mode = "guide" if frame else "replace"
        except (ValueError, argparse.ArgumentTypeError) as e:
            raise argparse.ArgumentError(self, str(e)) from e
        entry = ImageInput(path, strength, ImageBinding(frame, mode), crf)
        setattr(namespace, self.dest, [*getattr(namespace, self.dest), entry])


class WorkflowParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        ns = super().parse_args(args, namespace)
        ns.model_paths = ModelPaths(
            **{key: getattr(ns, key) for key in ModelPaths.__dataclass_fields__}
        )
        if ns.num_frames is None:
            if ns.auto_duration:
                lo, hi = ns.auto_duration
                if not 0 < lo <= hi:
                    self.error("Automatic duration requires 0 < minimum <= maximum")
                ns.num_frames = AutoDuration(lo, hi)
            else:
                ns.num_frames = AutoDuration()
        return ns


def workflow_parser(*, distilled=False):
    parser = WorkflowParser()
    for name in ModelPaths.__dataclass_fields__:
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=resolve_existing_path,
            required=name != "duration_head_path",
        )
    parser.add_argument(
        "--spatial-upsampler-path", type=resolve_existing_path, required=True
    )
    parser.add_argument("--lora", nargs="+", action=LoraAction)
    parser.add_argument(
        "--image", dest="images", nargs="+", action=ImageAction, default=[]
    )
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int, default=1536)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--frame-rate", type=float, default=24)
    parser.add_argument("--num-frames", type=int)
    parser.add_argument("--auto-duration", type=float, nargs=2)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--max-batch-size", type=int, default=1)
    # Accept legacy command lines. Only the Service rewrites prompts.
    parser.add_argument("--enhance-prompt", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--enhance-static-cache", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--offload-mode", choices=("none", "cpu", "disk"), default="none"
    )
    parser.set_defaults(
        quantization=None,
        compile=None,
        diffvae_optimization=None,
        hdr=None,
    )
    if not distilled:
        parser.add_argument("--negative-prompt", default=MODEL_NEGATIVE_PROMPT)
        parser.add_argument("--distilled-lora", action=LoraAction, nargs="+")
        parser.add_argument("--num-inference-steps", type=int, default=30)
        for channel, cfg in (("video", 3), ("audio", 7)):
            for option, default in (
                ("cfg-guidance-scale", cfg),
                ("stg-guidance-scale", 1),
                ("rescale-scale", 0.7),
            ):
                parser.add_argument(
                    f"--{channel}-{option}", type=float, default=default
                )
            parser.add_argument(f"--{channel}-skip-step", type=int, default=0)
            parser.add_argument(
                f"--{channel}-stg-blocks", type=int, nargs="*", default=[28]
            )
        parser.add_argument("--a2v-guidance-scale", type=float, default=3)
        parser.add_argument("--v2a-guidance-scale", type=float, default=3)
    return parser


MODEL_NEGATIVE_PROMPT = (
    "has_subtitles, has_blurbox, transition from black, transition to black, speech_ending_short, "
    "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
    "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
    "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
    "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
    "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
    "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
    "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
    "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
    "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
    "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
    "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts."
)
