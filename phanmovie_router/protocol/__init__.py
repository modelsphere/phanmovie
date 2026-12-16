"""Public workflow selectors shared by the HTTP router and generation APIs."""

TASKS = "/api/v3/contents/generations/tasks"
DEFAULT_REFERENCE_WORKFLOW = "dfr_msr"
WORKFLOWS = frozenset(("ti2vid_two_stages", "msr_two_stages", "dfr_high_quality", "dfr_msr"))
REFERENCE_WORKFLOWS = frozenset(("msr_two_stages", "dfr_msr"))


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
