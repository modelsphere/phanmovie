"""Submit a fixed workload and record throughput, states and downloaded outputs."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen
import shutil


def run(base, path, index, output):
    endpoint = base.rstrip("/") + "/api/v3/contents/generations/tasks"
    started = time.monotonic()
    with urlopen(
        Request(endpoint, path.read_bytes(), {"Content-Type": "application/json"}),
        timeout=60,
    ) as r:
        task = json.load(r)["task_id"]
    first_running = None
    deadline = started + 7200
    while time.monotonic() < deadline:
        with urlopen(endpoint + "/" + task, timeout=30) as r:
            status = json.load(r)
        if status["status"] == "running" and first_running is None:
            first_running = time.monotonic()
        if status["status"] in ("failed", "succeeded"):
            finished = time.monotonic()
            if status["status"] == "succeeded":
                with (
                    urlopen(status["url"], timeout=60) as r,
                    (output / f"{index}.mp4").open("wb") as f,
                ):
                    shutil.copyfileobj(r, f)
            return {
                "request": path.name,
                "id": task,
                "status": status["status"],
                "error": status.get("error"),
                "duration_s": finished - started,
                "queue_s": None if first_running is None else first_running - started,
            }
        time.sleep(1)
    raise RuntimeError(f"timed out waiting for {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("requests", type=Path, nargs="+")
    a = parser.parse_args()
    if min(a.clients, a.gpus) < 1:
        parser.error("clients and gpus must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(a.clients) as pool:
        results = list(
            pool.map(
                lambda t: run(a.base_url, t[1], t[0], a.output), enumerate(a.requests)
            )
        )
    elapsed = time.monotonic() - start
    successes = sum(r["status"] == "succeeded" for r in results)
    report = {
        "jobs": results,
        "elapsed_s": elapsed,
        "videos_per_gpu_hour": successes * 3600 / elapsed / a.gpus,
        "failures": len(results) - successes,
    }
    for field in ("duration_s", "queue_s"):
        values = sorted(r[field] for r in results if r[field] is not None)
        if values:
            import math

            report[field] = {
                "p50": statistics.median(values),
                "p95": values[math.ceil(0.95 * len(values)) - 1],
            }
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "jobs"}))
    return int(report["failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
