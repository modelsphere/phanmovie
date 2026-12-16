"""I2V LoRA comparison test - generates video pairs from reference images.

Run against a started service:
    python tests/test_i2v_comparison.py --base-url http://127.0.0.1:8000

Each pair uses identical image, prompt, seed, duration, and resolution,
varying only use_lora (None vs "phanmovie").
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen


# Supply your own PNG inputs in --images-dir.
I2V_PAIRS = [
    ("i2v", "first", "image1.png", "The camera moves slowly forward, keeping the subject centered.", 21),
    ("i2v", "second", "image2.png", "The camera pans to the right as the light softens.", 22),
]


def encode_image_base64(image_path):
    """Read and base64-encode an image file."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def open_request(url, token, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=body)
    if payload is not None:
        request.add_header("Content-Type", "application/json")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        return urlopen(request, timeout=60)
    except HTTPError as error:
        with error:
            detail = error.read(2000).decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code} {request.get_method()} {url}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"{request.get_method()} {url}: {error.reason}") from error


def read_json(url, token, payload=None):
    with open_request(url, token, payload) as response:
        data = json.load(response)
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected a JSON object from {url}")
    return data


def download_video(base_url, video_url, token, output):
    if not isinstance(video_url, str) or not video_url:
        raise RuntimeError("Succeeded task did not supply a video URL")
    url = urljoin(base_url + "/", video_url)
    if urlsplit(url)[:2] != urlsplit(base_url)[:2]:
        raise RuntimeError(f"Video URL points outside the configured service: {url}")
    partial = output.with_suffix(".part")
    try:
        with open_request(url, token) as response, partial.open("wb") as video:
            if response.headers.get_content_type() not in {"video/mp4", "application/octet-stream"}:
                raise RuntimeError(f"Unexpected download content type: {response.headers.get_content_type()}")
            expected = response.headers.get("Content-Length")
            shutil.copyfileobj(response, video)
        size = partial.stat().st_size
        if size == 0 or (expected is not None and size != int(expected)):
            raise RuntimeError(f"Incomplete download: received {size} bytes, expected {expected}")
        partial.replace(output)
        return size
    finally:
        partial.unlink(missing_ok=True)


def generate_i2v_video(category, name, image_path, prompt, seed, use_lora, args, token, output_dir):
    """Generate a single i2v video with the given parameters."""
    lora_suffix = "with_lora" if use_lora == "phanmovie" else "no_lora"
    job_name = f"{category}_{name}_{lora_suffix}"

    # Encode image as base64
    image_b64 = encode_image_base64(image_path)

    payload = {
        "model": "phan-m1",
        "content": [
            {
                "type": "image_url",
                "role": "first_frame",
                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
            },
            {
                "type": "text",
                "text": prompt,
            },
        ],
        "duration": args.duration,
        "resolution": args.resolution,
        "ratio": "adaptive",
        "fps": 24,
        "seed": seed,
        "use_lora": use_lora,
        "parameters": {"preprocess_prompt": False, "enhance_prompt": False},
    }

    started = time.monotonic()
    tasks_url = args.base_url + "/api/v3/contents/generations/tasks"
    created = read_json(tasks_url, token, payload)
    task_id = created.get("task_id")
    if not created.get("success") or not isinstance(task_id, str) or not task_id:
        raise RuntimeError(f"Unexpected submission response: {created}")
    print(f"[{job_name}] submitted {task_id} in {time.monotonic() - started:.1f}s", flush=True)

    status_url = tasks_url + "/" + quote(task_id, safe="")
    deadline = started + args.timeout
    previous = None
    while time.monotonic() < deadline:
        task = read_json(status_url, token)
        if task.get("id") != task_id:
            raise RuntimeError(f"Polling {task_id} returned a different task ID: {task.get('id')}")
        status = task.get("status")
        stage = (task.get("metadata") or {}).get("stage")
        if (status, stage) != previous:
            print(f"[{job_name}] {task_id} {status} {stage or ''}".rstrip(), flush=True)
            previous = status, stage
        if status == "succeeded":
            output = output_dir / f"{job_name}.mp4"
            size = download_video(args.base_url, task.get("url"), token, output)
            print(
                f"[{job_name}] downloaded {size} bytes to {output} in {time.monotonic() - started:.1f}s",
                flush=True,
            )
            return {"job": job_name, "task_id": task_id, "output": str(output), "success": True}
        if status == "failed":
            error_msg = task.get("error", "generation failed")
            print(f"[{job_name}] {task_id} failed: {error_msg}", file=sys.stderr, flush=True)
            return {"job": job_name, "task_id": task_id, "error": error_msg, "success": False}
        if status not in {"queued", "running"}:
            raise RuntimeError(f"{task_id}: unexpected status {status!r}")
        time.sleep(max(0, min(args.poll_interval, deadline - time.monotonic())))
    raise TimeoutError(f"{task_id}: polling exceeded {args.timeout:g}s (last state: {previous})")


def main():
    parser = argparse.ArgumentParser(
        description="Generate I2V video pairs comparing LTX with/without phanmovie LoRA."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Service URL without the v3 task path.")
    parser.add_argument("--duration", type=int, default=8, help="Video duration in seconds.")
    parser.add_argument("--resolution", default="480p", help="Short-edge resolution.")
    parser.add_argument("--poll-interval", type=float, default=3, help="Seconds between status polls.")
    parser.add_argument("--timeout", type=float, default=2400, help="Polling deadline in seconds.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/lora-comparison"),
        help="Output directory for comparison videos.",
    )
    parser.add_argument("--max-workers", type=int, default=2, help="Maximum concurrent video generations.")
    parser.add_argument("--images-dir", type=Path, default=Path("tests/references"))
    args = parser.parse_args()
    for _, _, filename, _, _ in I2V_PAIRS:
        if not (args.images_dir / filename).is_file():
            parser.error(f"missing input: {args.images_dir / filename}")
    args.base_url = args.base_url.rstrip("/")
    origin = urlsplit(args.base_url)
    if origin.scheme not in {"http", "https"} or not origin.netloc:
        parser.error("--base-url must be an HTTP(S) service URL")

    token = os.environ.get("PHANMOVIE_API_TOKEN", "").strip()
    if not token:
        print("Warning: PHANMOVIE_API_TOKEN not set.", file=sys.stderr)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir / f"i2v_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Generate all comparisons
    all_jobs = []
    for category, name, image_path, prompt, seed in I2V_PAIRS:
        all_jobs.append((category, name, args.images_dir / image_path, prompt, seed, None))
        all_jobs.append((category, name, args.images_dir / image_path, prompt, seed, "phanmovie"))

    results = []
    print(f"\n{'='*80}")
    print(f"Generating {len(all_jobs)} I2V videos ({len(I2V_PAIRS)} comparison pairs)")
    print(f"Duration: {args.duration}s, Resolution: {args.resolution}")
    print(f"{'='*80}\n")

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        pending = {
            executor.submit(generate_i2v_video, cat, name, img, prompt, seed, lora, args, token, output_dir): (cat, name, lora)
            for cat, name, img, prompt, seed, lora in all_jobs
        }
        for future in as_completed(pending):
            cat, name, lora = pending[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as error:
                lora_label = "with_lora" if lora == "phanmovie" else "no_lora"
                print(f"[{cat}_{name}_{lora_label}] exception: {error}", file=sys.stderr, flush=True)
                results.append({"job": f"{cat}_{name}_{lora_label}", "error": str(error), "success": False})

    summary_path = output_dir / "i2v_comparison_summary.json"
    summary = {
        "timestamp": timestamp,
        "type": "i2v",
        "total_videos": len(all_jobs),
        "comparison_pairs": len(I2V_PAIRS),
        "successful": sum(1 for r in results if r.get("success")),
        "failed": sum(1 for r in results if not r.get("success")),
        "results": results,
    }
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{'='*80}")
    print(f"Summary: {summary['successful']}/{len(all_jobs)} videos generated successfully")
    print(f"Report saved to: {summary_path}")
    print(f"{'='*80}\n")

    print("Comparison pairs:")
    for category, name, image_path, prompt, seed in I2V_PAIRS:
        no_lora = output_dir / f"{category}_{name}_no_lora.mp4"
        with_lora = output_dir / f"{category}_{name}_with_lora.mp4"
        print(f"\n[{category.upper()}] {name}:")
        print(f"  Without LoRA: {no_lora}")
        print(f"  With LoRA:    {with_lora}")

    return 0 if summary["successful"] == len(all_jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
