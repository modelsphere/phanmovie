"""Run against a started service: python tests/test_multi_dual_gpu.py --help."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen


NUM_USERS = 1
TASKS_PATH = "/api/v3/contents/generations/tasks"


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


def run_user(user, args, token, start, output_dir):
    payload = {
        "model": "phan-m1",
        "content": [
            {
                "type": "text",
                "text": """
写实风格特写：一支钢笔的笔尖蘸了蘸墨水瓶中的墨水，慢慢在纸上写下一横。
""".strip()
            }
        ],
        "duration": args.duration,
        "resolution": args.resolution,
        "ratio": "16:9",
        "fps": 24,
        "seed": 1234,
        "use_lora": None,
        "parameters": {"preprocess_prompt": False, "enhance_prompt": False},
    }
    start.wait(timeout=10)
    started = time.monotonic()
    tasks_url = args.base_url + TASKS_PATH
    created = read_json(tasks_url, token, payload)
    task_id = created.get("task_id")
    if not created.get("success") or not isinstance(task_id, str) or not task_id:
        raise RuntimeError(f"Unexpected submission response: {created}")
    print(f"[user {user}] submitted {task_id} in {time.monotonic() - started:.1f}s", flush=True)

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
            print(f"[user {user}] {task_id} {status} {stage or ''}".rstrip(), flush=True)
            previous = status, stage
        if status == "succeeded":
            output = output_dir / f"user-{user:02d}.mp4"
            size = download_video(args.base_url, task.get("url"), token, output)
            print(
                f"[user {user}] downloaded {size} bytes to {output} in {time.monotonic() - started:.1f}s",
                flush=True,
            )
            return task_id
        if status == "failed":
            raise RuntimeError(f"{task_id}: {task.get('error', 'generation failed')}")
        if status not in {"queued", "running"}:
            raise RuntimeError(f"{task_id}: unexpected status {status!r}")
        time.sleep(max(0, min(args.poll_interval, deadline - time.monotonic())))
    raise TimeoutError(f"{task_id}: polling exceeded {args.timeout:g}s (last state: {previous})")


def main():
    parser = argparse.ArgumentParser(description="Submit, poll and download five concurrent v3 T2V tasks.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Service URL without the v3 task path.")
    parser.add_argument("--duration", type=int, default=5, help="Video duration in seconds.")
    parser.add_argument("--resolution", default="1080p", help="Short-edge resolution, e.g. 256p or 512p.")
    parser.add_argument("--poll-interval", type=float, default=2, help="Seconds between status polls.")
    parser.add_argument("--timeout", type=float, default=1800, help="Polling deadline in seconds from submission.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/multi-dual-gpu"))
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    origin = urlsplit(args.base_url)
    if origin.scheme not in {"http", "https"} or not origin.netloc or origin.query or origin.fragment:
        parser.error("--base-url must be an HTTP(S) service URL without a query or fragment")
    if not (args.duration > 0 and 0 < args.poll_interval < float("inf") and 0 < args.timeout < float("inf")):
        parser.error("--duration, --poll-interval and --timeout must be positive and finite")

    token = os.environ.get("PHANMOVIE_API_TOKEN", "").strip()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(tempfile.mkdtemp(prefix="run-", dir=args.output_dir))
    start = threading.Barrier(NUM_USERS)
    finished = []
    with ThreadPoolExecutor(max_workers=NUM_USERS) as executor:
        pending = {
            executor.submit(run_user, user, args, token, start, output_dir): user
            for user in range(1, NUM_USERS + 1)
        }
        for future in as_completed(pending):
            try:
                finished.append(future.result())
            except Exception as error:
                print(f"[user {pending[future]}] failed: {error}", file=sys.stderr, flush=True)

    distinct = len(set(finished))
    if distinct != len(finished):
        print("Service returned duplicate task IDs.", file=sys.stderr)
    print(f"{len(finished)}/{NUM_USERS} downloads, {distinct} unique task IDs. Output: {output_dir}")
    return 0 if distinct == NUM_USERS else 1


if __name__ == "__main__":
    raise SystemExit(main())
