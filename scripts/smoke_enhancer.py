"""Exercise one explicitly configured prompt enhancer with synthetic media."""


import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from PIL import Image, ImageDraw

from app.config import get_settings
from phanmovie_service.preprocess import config_from_settings, run_for_job
from phanmovie_service.preprocess_msr import MsrReferences


def cases(directory):
    landscape = Image.new("RGB", (640, 360), "skyblue")
    draw = ImageDraw.Draw(landscape)
    draw.polygon([(0, 238), (186, 55), (364, 238)], fill="slategray")
    draw.polygon([(250, 238), (458, 90), (640, 238)], fill="gray")
    draw.rectangle([0, 230, 640, 360], fill="forestgreen")
    scene = str(directory / "landscape.png")
    landscape.save(scene)
    frames = []
    for name, x in [("left", 100), ("right", 540)]:
        frame = landscape.copy()
        ImageDraw.Draw(frame).ellipse([x - 32, 244, x + 32, 308], fill="red", outline="darkred", width=3)
        path = str(directory / f"{name}.png")
        frame.save(path)
        frames.append(path)
    left, right = frames
    motion = "The red ball rolls from the far left to the far right across the grass."
    explicit = MsrReferences((left,), scene, frozenset({1}))
    automatic = MsrReferences((scene, left), None, frozenset({2}), auto_background=True)
    return {
        "text": ("ti2vid_two_stages", '骑手挥手，说：“出发！”', {}),
        "first": ("ti2vid_two_stages", "The ball bounces once.", {"image": left}),
        "first-last": ("ti2vid_two_stages", motion, {"image": left, "last_image": right}),
        "msr": ("msr_two_stages", motion, {"msr_refs": explicit}),
        "msr-auto": ("msr_two_stages", "Use the empty landscape as the background. " + motion,
                     {"msr_refs": automatic}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["text", "first", "first-last", "msr", "msr-auto"])
    args = parser.parse_args()
    settings = get_settings()
    candidates = list(config_from_settings(settings).candidates())
    if len(candidates) != 1 or not candidates[0].configured or len(candidates[0].chat_urls) != 1:
        parser.error("set a single PHANMOVIE_ENHANCER_BASE_URL and PHANMOVIE_ENHANCER_MODEL")
    cfg = candidates[0]
    failures = []
    with TemporaryDirectory() as tmp:
        for name, (workflow, prompt, media) in cases(Path(tmp)).items():
            if args.case and args.case != name:
                continue
            start = monotonic()
            record = {"case": name, "model": cfg.model}
            try:
                text, info = run_for_job(workflow, prompt, settings, duration=5, **media)
                record["output"] = text
                if not text.strip() or text == prompt or info["model"] != cfg.model:
                    raise ValueError("expected a completed prompt rewrite")
                if any(tag in text.lower() for tag in ("<think>", "</think>")):
                    raise ValueError("rewrite contains reasoning tags")
                if name == "text" and "出发" not in text:
                    raise ValueError("original dialogue missing")
                if name == "first" and "red" not in text.lower():
                    raise ValueError("first-frame rewrite missed the ball's color")
                if name == "first-last" and not all(word in text.lower() for word in ("left", "right")):
                    raise ValueError("rewrite missed the transition between frames")
                if name.startswith("msr") and not all(part in text for part in (
                    "Image1:", "Image2: Scene.", "Audio1: the reference audio belongs to Image1.",
                )):
                    raise ValueError("unexpected reference layout")
                if name == "msr-auto":
                    layout = info["reference_layout"]
                    record["layout"] = layout
                    if layout["background_input_index"] != 1 or layout["audio_input_to_slot"] != {"2": 1}:
                        raise ValueError("automatic background or audio remapping failed")
            except Exception as exc:
                record["error"] = str(exc)
                failures.append(name)
            record["seconds"] = round(monotonic() - start, 2)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit("Failed cases: " + ", ".join(failures))


if __name__ == "__main__":
    main()
