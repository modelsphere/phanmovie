"""Prepare generation prompts for local and distributed workers."""

from contextlib import contextmanager
import logging
from typing import Any

from app.cluster.monitoring import NSFW, issue, preparation_code
from phanmovie_service import preprocess

logger = logging.getLogger(__name__)


def prompt_duration_for_enhance(params) -> float | None:
    """The clip length the enhancer should see.

    ``seconds`` is exact; ``num_frames`` is converted back at the task's fps.
    If neither was set (duration head will decide at runtime), return None and
    the enhancer uses its default word budget.
    """
    secs = getattr(params, "seconds", None)
    if isinstance(secs, (int, float)) and secs > 0:
        return float(secs)
    frames = getattr(params, "num_frames", None)
    fps = getattr(params, "fps", 24.0) or 24.0
    if isinstance(frames, int) and frames > 0 and fps > 0:
        return frames / fps
    return None


def _msr_references_for(params, workflow_name: str):
    """Build ``preprocess_msr.MsrReferences`` from validated MSR params.

    Only populated for the MSR workflow; other workflows have no such fields
    and the enhancer treats them as the single-image path.
    """
    if workflow_name not in {"msr_two_stages", "dfr_msr"}:
        return None
    from phanmovie_service import preprocess_msr

    audio_slots = set(getattr(params, "audio_slots", lambda: {})().keys())
    refs = getattr(params, "reference_images", []) or []
    return preprocess_msr.MsrReferences(
        subject_uris=tuple(refs),
        background_uri=getattr(params, "background_image", None),
        audio_slots=frozenset(sorted(audio_slots)),
        auto_background=getattr(params, "auto_classify_background", False),
    )


def preprocess_then_submit(
    job_id: str,
    workflow_name: str,
    raw_parameters: dict[str, Any],
    *,
    settings,
    job_store,
    workflow,
    supervisor_fn,
    record_attempt=None,
    enhancer_request=None,
) -> None:
    """Apply the Service prompt policy, persist the audit and submit the job."""
    if workflow is None:
        job_store.mark_failed(job_id, f"workflow {workflow_name!r} disappeared")
        return

    try:
        params = workflow.parameters_class.model_validate(raw_parameters)
    except Exception as e:
        job_store.mark_failed(job_id, f"job parameters failed to rehydrate: {e}",
                              monitoring=issue(preparation_code(e)))
        return

    # Only the preparing Service controls rewrites, even for previously queued jobs.
    params.preprocess_prompt = not getattr(settings, "service_disable_prompt_enhancement", False)
    if not params.preprocess_prompt:
        _submit_prepared(job_id, params, job_store, supervisor_fn, info={"kind": "disabled"})
        return

    # Preserve staged inputs even if the required rewrite fails.
    job_store.set_parameters(job_id, params.model_dump(mode="json"))

    @contextmanager
    def local_enhancer_request():
        job_store.set_stage(job_id, "preprocessing")
        try:
            yield
        finally:
            job_store.set_stage(job_id, "processing_queued")

    previous_model = None

    def on_attempt(model: str, result: str, *, code=None, intermediate=False) -> None:
        nonlocal previous_model
        # Only the last endpoint decides the outcome of a switch to a new model.
        from_model = None
        if not intermediate:
            if previous_model != model:
                from_model = previous_model
            previous_model = model
        logger.info("prompt enhancement attempt job_id=%s pool=%s model=%s result=%s code=%s",
                    job_id, workflow_name, model, result, code)
        if record_attempt is not None:
            try:
                record_attempt(workflow_name, model, result, code=code, from_model=from_model)
            except Exception:
                logger.exception("could not record prompt enhancement attempt for %s", job_id)

    try:
        enhanced, info = preprocess.run_for_job(
            workflow_name,
            params.prompt,
            settings,
            image=getattr(params, "image", None),
            last_image=getattr(params, "last_image", None),
            duration=prompt_duration_for_enhance(params),
            msr_refs=_msr_references_for(params, workflow.name),
            on_attempt=on_attempt,
            request_scope=enhancer_request or local_enhancer_request,
        )
        # Also check the final prompt after decoding and assembling MSR fields.
        preprocess.check_rewrite(enhanced)
        if not enhanced.strip():
            raise preprocess.PreprocessError("prompt enhancer returned an empty prompt", code="E2007")
        layout = info.get("reference_layout")
        if layout is not None:
            sources = list(params.reference_images)
            bg = layout["background_input_index"]
            order = layout["subject_input_indices"]
            updates = {"reference_images": [sources[i - 1] for i in order],
                       "background_image": sources[bg - 1] if bg else None,
                       "auto_classify_background": False,
                       "audio_ref1": None, "audio_ref2": None}
            for old_slot, uri in params.audio_slots().items():
                new_slot = order.index(old_slot) + 1
                updates[f"audio_ref{new_slot}"] = uri
            # Validate before committing either the layout or rewritten prompt.
            params = workflow.parameters_class.model_validate({**params.model_dump(), **updates})
    except Exception as exc:
        if isinstance(exc, preprocess.PreprocessError):
            monitoring = issue(exc.code, exc.model or previous_model)
        else:
            monitoring = issue(preparation_code(exc))
        level = logging.WARNING if monitoring["code"] == NSFW else logging.ERROR
        logger.log(level, "prompt enhancement stopped job_id=%s pool=%s model=%s code=%s",
                   job_id, workflow_name, monitoring["model"], monitoring["code"])
        job_store.mark_failed(job_id, "输入内容不合法，请修改提示词后重试", monitoring=monitoring)
        return

    _submit_prepared(job_id, params, job_store, supervisor_fn, info=info, enhanced=enhanced)


def _submit_prepared(job_id, params, job_store, supervisor_fn, *, info, enhanced=""):
    original_prompt = params.prompt
    if enhanced:
        params = params.model_copy(update={"prompt": enhanced})

    if getattr(params, "auto_classify_background", False):
        # No trustworthy classification: retain original order and existing four-subject cap.
        sources = params.reference_images
        params = type(params).model_validate({**params.model_dump(),
            "auto_classify_background": False, "reference_images": sources[:4]})
        info.update({
            "background_detection_fallback": True,
            "discarded_input_indices": list(range(5, len(sources) + 1)),
        })

    # Persist the effective parameters + audit fields. The dispatcher reads
    # these from the job at pick-time via ``job.parameters``.
    job_store.set_parameters(job_id, params.model_dump(mode="json"))
    info.update({
        "original_prompt": original_prompt,
        "enhanced_prompt": enhanced,
        "enhancement_fallback": False,
        "enhancement_error": "",
    })
    job_store.set_request_metadata(job_id, {"prompt_preprocess": info})

    job_store.set_stage(job_id, None)
    job = job_store.get(job_id)
    if job is None:
        return
    try:
        supervisor_fn().submit(job)
    except Exception as e:
        logger.exception("failed to submit job %s after preprocess", job_id)
        job_store.mark_failed(job_id, f"supervisor refused job: {e}")
