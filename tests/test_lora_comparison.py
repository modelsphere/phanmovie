"""Compare paired video generations with and without a configured style LoRA."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen


COMPARISON_PAIRS = [
    ("motion", "sailboat", "A red sailboat crosses a quiet lake from left to right. A fixed camera watches its wake.", 45),
    ("light", "sunrise", "Sunlight reaches the top of a snowy hill as mist disperses below.", 46),
    ("detail", "leaves", "A close-up of a raindrop rolling off a green leaf into a small pond.", 47),
]


def open_request(url, token, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=body)
    if payload is not None:
        request.add_header("Content-Type", "application/json")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        return urlopen(request, timeout=30)
    except HTTPError as error:
        with error:
            detail = error.read(1000).decode(errors="replace")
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


def generate_video(category, name, prompt, seed, use_lora, args, token, output_dir):
    """Generate a single video with the given parameters."""
    lora_suffix = "with_lora" if use_lora == "phanmovie" else "no_lora"
    job_name = f"{category}_{name}_{lora_suffix}"

    payload = {
        "model": "phan-m1",
        "content": [{"type": "text", "text": prompt}],
        "duration": args.duration,
        "resolution": args.resolution,
        "ratio": "16:9",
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
        description="Generate video pairs comparing LTX with/without phanmovie LoRA enhancement."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Service URL without the v3 task path.")
    parser.add_argument("--duration", type=int, default=5, help="Video duration in seconds.")
    parser.add_argument("--resolution", default="720p", help="Short-edge resolution, e.g. 480p, 720p, or 1080p.")
    parser.add_argument("--poll-interval", type=float, default=3, help="Seconds between status polls.")
    parser.add_argument("--timeout", type=float, default=1800, help="Polling deadline in seconds from submission.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/lora-comparison"),
        help="Output directory for comparison videos.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum concurrent video generations.",
    )
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    origin = urlsplit(args.base_url)
    if origin.scheme not in {"http", "https"} or not origin.netloc or origin.query or origin.fragment:
        parser.error("--base-url must be an HTTP(S) service URL without a query or fragment")
    if not (args.duration > 0 and 0 < args.poll_interval < float("inf") and 0 < args.timeout < float("inf")):
        parser.error("--duration, --poll-interval and --timeout must be positive and finite")

    token = os.environ.get("PHANMOVIE_API_TOKEN", "").strip()
    if not token:
        print("Warning: PHANMOVIE_API_TOKEN not set. Some services may reject requests.", file=sys.stderr)

    # Create output directory with timestamp
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Generate all comparison pairs
    all_jobs = []
    for category, name, prompt, seed in COMPARISON_PAIRS:
        # Each pair: one without LoRA, one with LoRA
        all_jobs.append((category, name, prompt, seed, None))
        all_jobs.append((category, name, prompt, seed, "phanmovie"))

    results = []
    print(f"\n{'='*80}")
    print(f"Generating {len(all_jobs)} videos ({len(COMPARISON_PAIRS)} comparison pairs)")
    print(f"{'='*80}\n")

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        pending = {
            executor.submit(generate_video, cat, name, prompt, seed, lora, args, token, output_dir): (cat, name, lora)
            for cat, name, prompt, seed, lora in all_jobs
        }
        for future in as_completed(pending):
            cat, name, lora = pending[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as error:
                lora_label = "with_lora" if lora == "phanmovie" else "no_lora"
                print(f"[{cat}_{name}_{lora_label}] exception: {error}", file=sys.stderr, flush=True)
                results.append({
                    "job": f"{cat}_{name}_{lora_label}",
                    "error": str(error),
                    "success": False
                })

    # Write summary report
    summary_path = output_dir / "comparison_summary.json"
    summary = {
        "timestamp": timestamp,
        "total_videos": len(all_jobs),
        "comparison_pairs": len(COMPARISON_PAIRS),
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

    # Print comparison pairs for easy review
    print("Comparison pairs:")
    for category, name, _, _ in COMPARISON_PAIRS:
        no_lora = output_dir / f"{category}_{name}_no_lora.mp4"
        with_lora = output_dir / f"{category}_{name}_with_lora.mp4"
        print(f"\n[{category.upper()}] {name}:")
        print(f"  Without LoRA: {no_lora}")
        print(f"  With LoRA:    {with_lora}")

    return 0 if summary["successful"] == len(all_jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
