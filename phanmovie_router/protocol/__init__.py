"""Public input rules and workflow selectors shared by the router and generation APIs."""

import re

TASKS = "/api/v3/contents/generations/tasks"
DEFAULT_REFERENCE_WORKFLOW = "dfr_msr"
WORKFLOWS = frozenset(("ti2vid_two_stages", "msr_two_stages", "dfr_high_quality", "dfr_msr"))
REFERENCE_WORKFLOWS = frozenset(("msr_two_stages", "dfr_msr"))


# Check syntax without allocating a decoded copy of each asset in the router.
_INLINE_MEDIA = re.compile(
    r"(?:data:(?:[A-Za-z0-9.+_-]+/[A-Za-z0-9.+_-]+)?(?:;[A-Za-z0-9_-]+=[A-Za-z0-9._+-]+)*;base64,)?"
    r"([A-Za-z0-9+/]++={0,2})"
)


def media_payload(value, field):
    """Keep the v3 wire keys while requiring inline Base64 for all media."""
    if field != "background_image" and isinstance(value, dict):
        value = value.get("url")
    if isinstance(value, str):
        value = value.strip()
    if field == "background_image" and value in (None, "", "skipped"):
        return value
    match = _INLINE_MEDIA.fullmatch(value) if isinstance(value, str) else None
    if not match or (match.end(1) - match.start(1)) % 4:
        raise ValueError(f"{field} must contain Base64 data. Media URLs are not supported.")
    return value


def v3_workflow(body, settings):
    if "workflow" in body:
        selected = body["workflow"]
        if not isinstance(selected, str) or selected not in WORKFLOWS:
            raise ValueError("unsupported workflow")
        return selected
    background = body.get("background_image")
    if isinstance(background, str) and background.strip() not in ("", "skipped"):
        return settings.reference_workflow
    content = body.get("content")
    if isinstance(content, list) and any(
        isinstance(block, dict)
        and block.get("type") == "image_url"
        and block.get("role") in (None, "reference_image", "background_image")
        for block in content
    ):
        return settings.reference_workflow
    return "ti2vid_two_stages"
