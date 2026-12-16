"""Resolve shared media inputs during preparation or local inference."""

import base64
import os
import uuid

import httpx


def decode_inline_asset(value: str, kind: str) -> tuple[bytes, str | None]:
    mime = None
    if value.startswith("data:"):
        header, sep, value = value.partition(",")
        if not sep or ";base64" not in header:
            raise ValueError("asset data URL must contain base64 data")
        mime = header[5:].split(";")[0]
    try:
        return base64.b64decode(value, validate=True), mime
    except ValueError as exc:
        raise ValueError(f"invalid {kind} base64 payload") from exc


def materialise_input(path: str, work_dir: str) -> str:
    """Resolve one media input to a path the GPU child can open.

    Absolute local paths pass through untouched (they are read-only inputs and
    may live on a shared mount). ``http(s)://`` inputs are fetched once into the
    job's scratch dir.
    """
    if path.startswith(("http://", "https://")):
        os.makedirs(work_dir, exist_ok=True)
        suffix = os.path.splitext(path.split("?", 1)[0])[1] or ".bin"
        local = os.path.join(work_dir, f"ref_{uuid.uuid4().hex[:12]}{suffix}")
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            resp = client.get(path)
            resp.raise_for_status()
        with open(local, "wb") as fh:
            fh.write(resp.content)
        return local
    if not os.path.isabs(path):
        raise ValueError(f"media inputs must be absolute paths or http(s) URLs, got {path!r}")
    if not os.path.isfile(path):
        raise ValueError(f"media input does not exist: {path}")
    return path
