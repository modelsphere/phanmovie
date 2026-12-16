"""Quick single-pair test for debugging."""
import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def open_request(url, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(url, data=body)
    if payload is not None:
        request.add_header("Content-Type", "application/json")
    try:
        return urlopen(request, timeout=30)
    except HTTPError as error:
        with error:
            detail = error.read(1000).decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"URL error: {error.reason}") from error


def read_json(url, payload=None):
    with open_request(url, payload) as response:
        return json.load(response)


def main():
    # Test a simple prompt
    prompt = """A photorealistic close-up shot frames a clear glass on a wooden table. A hand enters from the right, tilting a water pitcher. Clear water pours from the pitcher into the glass, creating ripples and bubbles as the glass gradually fills. The camera remains static. The sound of pouring water."""

    base_url = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    tasks_url = base_url + "/api/v3/contents/generations/tasks"

    payload = {
        "model": "phan-m1",
        "content": [{"type": "text", "text": prompt}],
        "duration": 5,
        "resolution": "480p",
        "ratio": "16:9",
        "fps": 24,
        "seed": 42001,
        "use_lora": None,
        "parameters": {"preprocess_prompt": False, "enhance_prompt": False},
    }

    print("Submitting task...")
    try:
        created = read_json(tasks_url, payload)
        print(f"Response: {json.dumps(created, indent=2)}")

        if created.get("success"):
            task_id = created.get("task_id")
            print(f"\nTask ID: {task_id}")
            print("Polling for status...")

            status_url = tasks_url + "/" + quote(task_id, safe="")
            for i in range(10):
                time.sleep(3)
                task = read_json(status_url)
                status = task.get("status")
                stage = (task.get("metadata") or {}).get("stage")
                print(f"  [{i+1}] Status: {status}, Stage: {stage}")
                if status in {"succeeded", "failed"}:
                    break
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
