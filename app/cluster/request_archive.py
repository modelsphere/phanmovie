"""Private request inputs on the shared volume, independent of job expiry."""

from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from app.media import decode_inline_asset

REQUEST_RETENTION = timedelta(days=30)


def archive_dir(job):
    day = datetime.fromtimestamp(job.requested_at, UTC).date()
    return Path(job.output_dir) / "_request_archive" / day.isoformat() / job.id


def _write_json(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False)
            f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _store_image(directory, index, role, source):
    try:
        blob, mime = decode_inline_asset(source, "image")
    except ValueError:
        # Pre-upgrade jobs may contain signed URLs. Never retain raw values.
        return None
    if not blob:
        return None
    suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
              "image/gif": ".gif"}.get(mime, ".img")
    path = directory / f"image-{index}{suffix}"
    path.write_bytes(blob)
    return {"role": role, "file": path.name}


def save_request(job, data, *, recovered=False):
    directory = archive_dir(job)
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    texts = []
    sources = []
    for block in data["content"]:
        if block["type"] == "text":
            texts.append(block["text"])
        elif block["type"] == "image_url":
            value = block["image_url"]
            if isinstance(value, dict):
                value = value["url"]
            sources.append((block.get("role") or "reference_image", value.strip()))
    background = (data.get("background_image") or "").strip()
    if background and background != "skipped":
        sources.append(("background_image", background))
    images = []
    for role, source in sources:
        image = _store_image(directory, len(images) + 1, role, source)
        if image is not None:
            images.append(image)
    record = {
        "task_id": job.id, "requested_at": job.requested_at, "workflow": job.workflow_name,
        "text": texts,
        "images": images,
    }
    if recovered:
        record["recovered_from_job"] = True
    _write_json(directory / "request.json", record)
    save_rewrite(job)


def save_rewrite(job):
    directory = archive_dir(job)
    if not (directory / "request.json").is_file():
        return
    audit = job.request_metadata.get("prompt_preprocess", {})
    _write_json(directory / "rewrite.json", {
        "original_prompt": audit.get("original_prompt", ""),
        "enhanced_prompt": audit.get("enhanced_prompt") or None,
        "enhancement_fallback": bool(audit.get("enhancement_fallback")),
        "effective_prompt": job.parameters.get("prompt", audit.get("original_prompt", "")),
    })


def _parameter_images(params):
    for key, role in (("image", "first_frame"), ("last_image", "last_frame"),
                      ("background_image", "background_image")):
        if params.get(key):
            yield role, params[key]
    for value in params.get("reference_images") or ():
        yield "reference_image", value


def preserve_before_expiry(job, now=None):
    """Keep available data for pre-upgrade jobs before their scratch is removed."""
    if "v3" not in job.request_metadata:
        return
    directory = archive_dir(job)
    if date.fromisoformat(directory.parent.name) < _cutoff(now):
        return
    if (directory / "request.json").is_file():
        save_rewrite(job)
        return
    raw = Path(job.output_dir) / "_scratch" / job.id / "input.json"
    params = job.parameters
    if raw.resolve() == raw and raw.is_file():
        try:
            recovered = json.loads(raw.read_text())
            if isinstance(recovered, dict):
                params = recovered
        except ValueError:
            pass  # A damaged input file may have caused preparation to fail.
    prompt = job.request_metadata.get("prompt_preprocess", {}).get("original_prompt", params.get("prompt", ""))
    content = [{"type": "text", "text": prompt}]
    for role, value in _parameter_images(params):
        # Only recover inline originals. Prepared files can come from legacy
        # downloads, and a Base64 JPEG may itself begin with a slash.
        if not Path(value).is_relative_to(job.output_dir):
            content.append({"type": "image_url", "role": role, "image_url": value})
    save_request(job, {"content": content}, recovered=True)


def _cutoff(now):
    today = (datetime.now(UTC) if now is None else datetime.fromtimestamp(now, UTC)).date()
    return today - REQUEST_RETENTION


def clean_request_archives(root, now=None, *, check_session=None):
    parent = Path(root) / "_request_archive"
    if parent.is_symlink() or not parent.is_dir():
        return 0
    removed = 0
    cutoff = _cutoff(now)
    for directory in parent.iterdir():
        try:
            day = date.fromisoformat(directory.name)
        except ValueError:
            continue
        if directory.name == day.isoformat() and day < cutoff and not directory.is_symlink() and directory.is_dir():
            try:
                if check_session is not None:
                    check_session()
                shutil.rmtree(directory)
                removed += 1
            except FileNotFoundError:
                pass  # A maintenance process from the other pool cleaned it.
    return removed
