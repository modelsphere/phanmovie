"""Resolve shared media inputs during preparation or local inference."""

import base64
import os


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


def local_media_path(path: str) -> str:
    """Only staged files and absolute paths on shared storage reach workers."""
    if not os.path.isabs(path):
        raise ValueError("media inputs must be absolute local paths")
    if not os.path.isfile(path):
        raise ValueError(f"media input does not exist: {path}")
    return path
