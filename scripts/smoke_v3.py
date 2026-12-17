#!/usr/bin/env python3
"""Exercise the v3 API: submit T2V/MSR, poll, and download final MP4 files.

Start app.server first. No torch, model weights or third-party client libraries
are needed here. MSR assets default to tests/references/{image1..3.png,audio1..2.mp3}.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
from http.client import HTTPException
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
TASKS = '/api/v3/contents/generations/tasks'
TRANSIENT = {502, 503, 504}


class ApiError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f'HTTP {status}: {message}')
        self.status = status


def print_response(method, url, status, raw):
    """Print every API response body, including unchanged polls and HTTP errors."""
    try:
        body = json.loads(raw)
        text = json.dumps(body, ensure_ascii=False, indent=2)
    except (ValueError, UnicodeDecodeError):
        text = raw.decode('utf-8', errors='replace')
    print(f'[response] {method} {url} (HTTP {status})\n{text}', flush=True)


def request_json(method, url, *, payload=None, timeout=60):
    headers = {'Accept': 'application/json'}
    data = None
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(payload).encode('utf-8')
    try:
        with urlopen(Request(url, data=data, headers=headers, method=method), timeout=timeout) as response:
            raw = response.read()
            print_response(method, url, response.status, raw)
    except HTTPError as exc:
        raw = exc.read()
        print_response(method, url, exc.code, raw)
        detail = raw.decode('utf-8', errors='replace')
        raise ApiError(exc.code, detail[:1000]) from exc
    try:
        result = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise RuntimeError('server returned non-JSON data') from exc
    if not isinstance(result, dict):
        raise RuntimeError('server returned a non-object JSON response')
    return result


def media_data_url(path, mime):
    return 'data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def reference_files(directory):
    files = [directory / f'image{i}.png' for i in range(1, 4)]
    files += [directory / f'audio{i}.mp3' for i in range(1, 3)]
    missing = [str(p) for p in files if not p.is_file() or not p.stat().st_size]
    if missing:
        raise ValueError('missing or empty reference files:\n  ' + '\n  '.join(missing))
    return files


def build_payload(case, args):
    text = args.t2v_prompt if case == 't2v' else args.msr_prompt
    content = [{'type': 'text', 'text': text}]
    if case == 'msr':
        files = reference_files(args.references_dir)
        content += [{'type': 'image_url', 'role': 'reference_image',
                     'image_url': media_data_url(p, 'image/png')} for p in files[:3]]
        content += [{'type': 'audio_url', 'role': 'reference_audio',
                     'audio_url': media_data_url(p, 'audio/mpeg')} for p in files[3:]]
    payload = dict(model='phan-m1', content=content, resolution=args.resolution,
                   ratio=args.ratio, duration=args.duration, fps=24, seed=args.seed)
    if case == 'msr':
        payload['msr_version'] = args.msr_version
    # Do not print the JSON: it contains potentially large/private media payloads.
    if len(json.dumps(payload).encode('utf-8')) > 32 * 1024 * 1024:
        raise ValueError('request exceeds the server 32 MiB limit; compress images or shorten audio')
    return payload


def poll_task(base_url, task_id, *, timeout, interval, request_timeout):
    deadline = time.monotonic() + timeout
    previous = None
    endpoint = base_url + TASKS + '/' + quote(task_id, safe='')
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f'task {task_id} timed out; it may still be running on the server')
        try:
            result = request_json('GET', endpoint, timeout=min(request_timeout, remaining))
        except ApiError as exc:
            if exc.status not in TRANSIENT:
                raise
            print(f'  temporary gateway error: {exc.status}; retrying', flush=True)
        except (URLError, TimeoutError) as exc:
            print(f'  temporary connection error: {exc}; retrying', flush=True)
        else:
            status = result.get('status')
            stage = (result.get('metadata') or {}).get('stage')
            if (status, stage) != previous:
                print(f'  status={status}' + (f' stage={stage}' if stage else ''), flush=True)
                previous = (status, stage)
            if status == 'succeeded':
                return result
            if status == 'failed':
                raise RuntimeError(f'task {task_id} failed: {result.get("error", "unknown error")}')
            if status not in ('queued', 'running'):
                raise RuntimeError(f'unexpected task status: {status!r}')
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(interval, remaining))


def download_video(url, destination, *, timeout):
    if urlparse(url).scheme not in ('http', 'https'):
        raise ValueError('download URL must use HTTP(S)')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix('.mp4.part')
    size = 0
    try:
        with urlopen(Request(url, headers={'Accept': 'video/mp4'}), timeout=timeout) as response:
            if 'json' in response.headers.get('Content-Type', '') or 'text/html' in response.headers.get('Content-Type', ''):
                raise RuntimeError('download endpoint returned JSON/HTML instead of a video')
            length = response.headers.get('Content-Length')
            with partial.open('wb') as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    size += len(chunk)
        if not size or (length is not None and int(length) != size):
            raise RuntimeError('empty or incomplete video download')
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return size


def run_case(case, args):
    base = args.url.rstrip('/')
    payload = build_payload(case, args)
    print(f'[{case}] POST {base}{TASKS}', flush=True)
    # A POST is never automatically retried: that could create duplicate jobs.
    accepted = request_json('POST', base + TASKS, payload=payload, timeout=args.request_timeout)
    task_id = accepted.get('task_id') or accepted.get('id')
    if accepted.get('success') is not True or not isinstance(task_id, str) or not task_id:
        raise RuntimeError(f'invalid task acceptance response: {accepted}')
    print(f'  task_id={task_id} workflow={accepted.get("workflow_type")}', flush=True)
    for warning in accepted.get('warnings', []):
        print(f'  warning: {warning}', flush=True)
    result = poll_task(base, task_id, timeout=args.timeout,
                       interval=args.poll_interval, request_timeout=args.request_timeout)
    url = result.get('url') or (result.get('content') or {}).get('video_url')
    if not isinstance(url, str) or not url:
        raise RuntimeError('succeeded task has no video URL')
    # Absolute response URLs are kept intact, including proxy prefixes.
    url = urljoin(base + '/', url)
    filename = case + '_' + re.sub(r'[^a-zA-Z0-9_-]', '_', task_id) + '.mp4'
    output = args.output_dir / filename
    size = download_video(url, output, timeout=args.request_timeout)
    print(f'[{case}] PASS: {output} ({size:,} bytes)', flush=True)
    return output


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', '--base-url', default='http://127.0.0.1:8000', help='server URL, including proxy prefix if needed')
    p.add_argument('--case', choices=('all', 't2v', 'msr'), default='all')
    p.add_argument('--references-dir', type=Path, default=ROOT / 'tests/references')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/api_v3_smoke')
    p.add_argument('--duration', type=int, default=5)
    p.add_argument('--resolution', default='480p')
    p.add_argument('--ratio', default='16:9')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--msr-version', choices=('v1', 'v2'), default='v1')
    p.add_argument('--timeout', type=float, default=1800, help='poll deadline in seconds, per task')
    p.add_argument('--poll-interval', type=float, default=3)
    p.add_argument('--request-timeout', type=float, default=60)
    p.add_argument('--t2v-prompt', default='A cinematic close-up of a cat sitting by a window, slowly turning its head toward the camera. Soft daylight, a static camera, quiet room ambience.')
    p.add_argument('--msr-prompt', default='Create a coherent shot using @Image1, @Image2 and @Image3 as visual references. Use @Audio1 as the voice reference for the subject in @Image1, and @Audio2 for the subject in @Image2. The camera stays steady.')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if any(not math.isfinite(x) or x <= 0 for x in (args.timeout, args.request_timeout, args.poll_interval)) or args.duration < 1:
            raise ValueError('timeouts, poll interval and duration must be positive')
        if urlparse(args.url).scheme not in ('http', 'https'):
            raise ValueError('--url must use HTTP(S)')
        cases = ('t2v', 'msr') if args.case == 'all' else (args.case,)
        # Validate MSR inputs before spending GPU time on either test.
        if 'msr' in cases:
            reference_files(args.references_dir)
        failed = False
        for case in cases:
            try:
                run_case(case, args)
            except (OSError, ValueError, RuntimeError, HTTPException) as exc:
                print(f'[{case}] FAIL: {exc}', file=sys.stderr, flush=True)
                failed = True
        return 1 if failed else 0
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
