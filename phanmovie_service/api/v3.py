"""V3 wire protocol over existing jobs, preprocessing and GPU workers."""
import hashlib
import hmac
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid

from flask import Blueprint, current_app, jsonify, request, send_file, url_for
import httpx
from psycopg.errors import LockNotAvailable, QueryCanceled
from psycopg_pool import PoolTimeout
from werkzeug.exceptions import BadRequest, UnsupportedMediaType

from phanmovie_service import preprocess
from app.cluster.request_archive import archive_dir, archive_download, remote_image_name
from app.media import decode_inline_asset, materialise_input
from phanmovie_service.job_preprocess import preprocess_then_submit
from phanmovie_router.protocol import REFERENCE_WORKFLOWS, TASKS, v3_workflow
from phanmovie_router.protocol.errors import error_response

bp = Blueprint('v3', __name__)
MODEL = 'phan-m1'
OUTPUT_DOWNLOAD_PATH = '/download/output/'
PROMPT_TRACE_HEADER = 'X-Phanmovie-Prompt-Trace'
# First/last-frame requests may omit the text block; this stands in for it so the
# prompt enhancer (or, with it disabled, the model itself) still gets a prompt.
FLI_DEFAULT_PROMPT = (
    'A continuous single shot smoothly connects the starting image to the ending image. '
    'The subject moves naturally toward the final pose and position, preserving identity, '
    'clothing, scene geometry and consistent lighting.'
    ' Progress continuously through the transition across the entire clip, reaching the '
    'ending composition only in the final moment.'
)


def console_advanced_defaults(settings):
    """Shared defaults for v3 task inputs and the console's editable fields.

    Dev guider values come from Settings (defaulting to the LTX 2.5 preset). MSR keeps its
    own CFG recipe and configurable stage-one step count.
    """
    from app.workflows.base import DEFAULT_NEGATIVE_PROMPT
    return {
        'ti2vid_two_stages': dict(negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                                 **settings.stage1_guider_defaults()),
        'msr_two_stages': dict(negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                              num_inference_steps=settings.msr_num_inference_steps,
                              video_cfg=3.0, audio_cfg=7.0),
    }


def dimensions(resolution, ratio):
    # Match the requested short edge, then snap down/up to a legal 64-pixel grid.
    match = re.fullmatch(r'(\d+)p', str(resolution))
    aspect = re.fullmatch(r'(\d+):(\d+)', str(ratio))
    if not match or not aspect:
        raise ValueError('invalid resolution/ratio')
    short = int(match[1])
    a, b = map(int, aspect.groups())
    if not 256 <= short <= 1920 or min(a, b) <= 0:
        raise ValueError('invalid resolution/ratio')
    width, height = ((short * a / b, short) if a >= b else (short, short * b / a))
    width, height = (max(256, int(v / 64 + 0.5) * 64) for v in (width, height))
    if max(width, height) > 1920:
        raise ValueError('requested dimensions exceed current backend limit of 1920 pixels')
    return width, height


def adaptive_dimensions(resolution, image_size, divisor=64):
    """Fit the first-frame aspect to the requested short edge and LTX grid."""
    dimensions(resolution, '1:1')  # validate resolution without loading a model
    width, height = image_size
    aspect = max(width, height) / min(width, height)
    if aspect > 1920 / 256:
        raise ValueError('first-frame aspect ratio cannot fit the backend size limits')
    short = min(int(resolution[:-1]), 1920 / aspect)
    short = max(256, int(short / divisor + 0.5) * divisor)
    long = int(short * aspect / divisor + 0.5) * divisor
    if long > 1920:
        long = 1920 // divisor * divisor
        short = max(256, int(long / aspect / divisor + 0.5) * divisor)
    return (long, short) if width >= height else (short, long)


def _payload(block, kind):
    value = block.get(kind + '_url')
    if isinstance(value, dict):
        value = value.get('url')
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{kind}_url must be a URL or base64 string')
    return value.strip()


def parse_request(data, settings):
    if not isinstance(data, dict):
        raise ValueError('request body must be a JSON object')
    if data.get('model') != MODEL:
        raise ValueError(f'model must be {MODEL!r}')
    content = data.get('content')
    if not isinstance(content, list) or not content:
        raise ValueError('content must be a non-empty list')
    text, images, audios, backgrounds, first_frames, last_frames = [], [], [], [], [], []
    for block in content:
        if not isinstance(block, dict):
            raise ValueError('each content block must be an object')
        kind, role = block.get('type'), block.get('role')
        if kind == 'video_url':
            raise ValueError('video inputs are not supported')
        if role in ('first_frame', 'last_frame') and kind != 'image_url':
            raise ValueError(f'{role} requires type=image_url')
        if kind == 'text':
            if not isinstance(block.get('text'), str):
                raise ValueError('text must be a string')
            text.append(block['text'])
        elif kind == 'image_url':
            if role not in (None, 'reference_image', 'background_image', 'first_frame', 'last_frame'):
                raise ValueError('invalid image role')
            target = (first_frames if role == 'first_frame' else last_frames if role == 'last_frame'
                      else backgrounds if role == 'background_image' else images)
            target.append(_payload(block, 'image'))
        elif kind == 'audio_url':
            if role not in (None, 'reference_audio'):
                raise ValueError('invalid audio role')
            audios.append(_payload(block, 'audio'))
        else:
            raise ValueError(f'unsupported content type: {kind!r}')
    prompt = '\n'.join(text).strip()
    is_fli = bool(first_frames and last_frames)
    if not prompt:
        if not is_fli:
            raise ValueError('a non-empty text prompt is required')
        prompt = FLI_DEFAULT_PROMPT
    prompt = re.sub(r'@(?:图片|Image)\s*(\d+)', r'Image\1', prompt, flags=re.I)
    prompt = re.sub(r'@(?:音频|Audio)\s*(\d+)', r'Audio\1', prompt, flags=re.I)
    warnings = []
    if len(first_frames) > 1:
        raise ValueError('at most one first_frame image is supported')
    if len(last_frames) > 1:
        raise ValueError('at most one last_frame image is supported')
    if last_frames and not first_frames:
        raise ValueError('last_frame requires a first_frame image')
    background_control = data.get('background_image')
    if background_control is not None and not isinstance(background_control, str):
        raise ValueError('background_image must be skipped, a URL/base64 string, null or empty')
    background_control = background_control.strip() if background_control else None
    if background_control and background_control != 'skipped':
        if backgrounds:
            raise ValueError('background_image must not duplicate a background content block')
        backgrounds.append(background_control)
    if background_control == 'skipped' and backgrounds:
        raise ValueError('background_image=skipped conflicts with an explicit background image')
    if first_frames and (images or backgrounds or audios):
        raise ValueError('first_frame/last_frame cannot be mixed with reference images, backgrounds or audio')
    auto_background = bool(images and not backgrounds and background_control != 'skipped')
    version = data.get('msr_version', 'v1')
    if version not in ('v1', 'v2'):
        warnings.append(f'unknown msr_version {version!r}; defaulting to v1')
        version = 'v1'
    image_limit = 5 if auto_background else 4
    if len(images) > image_limit:
        warnings.append(f'current request supports {image_limit} reference candidates; later images were discarded')
        images = images[:image_limit]
    if len(backgrounds) > 1:
        raise ValueError('at most one background_image is supported')
    if len(audios) > 2:
        warnings.append('current backend supports 2 audio references; later audio was discarded')
        audios = audios[:2]
    is_msr = bool(images or backgrounds)
    if audios and not is_msr:
        warnings.append('audio references without images are ignored for T2V')
        audios = []
    if len(audios) > len(images):
        raise ValueError('each reference audio requires a matching subject image')
    if is_msr and version == 'v2':
        warnings.append('v2 protocol accepted; uses configured MSR backend, not the 9-image/3-audio template')
    duration = data.get('duration', 5)
    fps = data.get('fps', 24)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 1:
        raise ValueError('duration must be a finite number >= 1 second')
    duration = int(duration)
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 1 <= fps <= 60 or int(fps) != fps:
        raise ValueError('fps must be an integer in [1, 60]')
    seed = data.get('seed')
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63):
        raise ValueError('seed must be a non-negative integer below 2**63')
    resolution = data.get('resolution', '768p')
    ratio = data.get('ratio', 'adaptive' if first_frames else '16:9')
    if first_frames and ratio != 'adaptive':
        raise ValueError('first_frame requires ratio=adaptive')
    # Actual adaptive dimensions are resolved after image staging, off-thread.
    width, height = dimensions(resolution, '1:1' if first_frames else ratio)
    style_key = data.get('use_lora', 'phanmovie')
    if style_key is not None and (not isinstance(style_key, str) or style_key not in settings.style_loras()):
        raise ValueError('unknown use_lora key')
    params = dict(prompt=prompt, width=width, height=height, seconds=duration, fps=fps,
                  seed=seed, style_lora_key=style_key if style_key is not None else '')
    if first_frames:
        params['image'] = first_frames[0]
    if is_fli:
        params['last_image'] = last_frames[0]
    workflow = v3_workflow(data, settings)
    if (workflow in REFERENCE_WORKFLOWS) != is_msr:
        raise ValueError('MSR workflows require reference images; use first_frame for two-stage or DFR image input')
    if is_fli and workflow != 'ti2vid_two_stages':
        raise ValueError('last_frame is only supported by the ti2vid_two_stages workflow')
    if is_msr:
        params.update(reference_images=images, background_image=backgrounds[0] if backgrounds else None,
                      auto_classify_background=auto_background)
        params.update({f'audio_ref{i+1}': audio for i, audio in enumerate(audios)})
    # Optional native controls used by our console, namespaced away from the
    # external protocol's fixed fields. Never allow a client to select paths.
    controls = data.get('parameters', {})
    allowed = {'preprocess_prompt', 'enhance_prompt', 'negative_prompt',
               'num_inference_steps', 'video_cfg', 'audio_cfg', 'video_stg',
               'audio_stg', 'video_rescale', 'audio_rescale', 'last_image_strength',
               'reference_frames',
               'reference_strength', 'audio_reference_strength', 'msr_stage_2',
               'spatial_upscalings', 'temporal_upscalings'}
    if not isinstance(controls, dict) or set(controls) - allowed:
        raise ValueError('invalid native parameters')
    params.update(console_advanced_defaults(settings).get(workflow, {}))
    params.update(controls)
    if workflow == 'ti2vid_two_stages':
        for key, value in settings.stage1_guider_defaults().items():
            if params.get(key) is None:
                params[key] = value
    if params.get('spatial_upscalings') == 2:
        width, height = width // 128 * 128, height // 128 * 128
        params.update(width=width, height=height)
    return workflow, params, dict(resolution=resolution, ratio=ratio, duration=duration,
                                 workflow=workflow,
                                 dimensions=None if first_frames else f'{width}x{height}', msr_version=version,
                                 workflow_type=('MSR' if version == 'v2' else 'MSR_V1') if is_msr else 'FLI' if is_fli else 'I2V' if first_frames else 'T2V'), warnings


def _stage_asset(value, kind, work_dir, *, download=False):
    mime = None
    if value.startswith(('http://', 'https://')):
        if not download:
            return value
        import certifi
        import urllib3
        try:
            with urllib3.PoolManager(cert_reqs='CERT_REQUIRED', ca_certs=certifi.where()) as pool:
                response = pool.request('GET', value, preload_content=False,
                                        timeout=urllib3.Timeout(connect=10, read=30),
                                        retries=urllib3.Retry(total=2, redirect=2, connect=0, read=0, status=0))
                try:
                    if response.status >= 400:
                        raise ValueError(f'image download failed: HTTP {response.status}')
                    blob = response.read(24 * 1024 * 1024 + 1)
                finally:
                    response.close()
                    response.release_conn()
        except urllib3.exceptions.HTTPError as exc:
            raise ValueError(f'image download failed: {exc}') from exc
    else:
        blob, mime = decode_inline_asset(value, kind)
    if not blob or len(blob) > 24 * 1024 * 1024:
        raise ValueError('asset must contain 1..24 MiB of data')
    suffix = {'image/jpeg': '.jpg', 'image/png': '.png', 'audio/mpeg': '.mp3',
              'audio/wav': '.wav'}.get(mime, '.png' if kind == 'image' else '.wav')
    path = Path(work_dir) / (uuid.uuid4().hex + suffix)
    path.write_bytes(blob)
    if kind == 'image':
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
    return str(path)


def _stage_image(job, value, *, archive_requests, frame=False):
    if not value.startswith(('http://', 'https://')):
        return _stage_asset(value, 'image', job.work_dir)
    archive = archive_dir(job)
    target = archive / remote_image_name(value)
    if archive_requests and target.is_file():
        local = Path(job.work_dir) / (uuid.uuid4().hex + target.suffix)
        shutil.copyfile(target, local)
        return str(local)
    # Keep the original download before EXIF conversion or MSR slot reordering.
    # MSR keeps its existing media downloader and the enhancer reuses its bytes.
    if frame:
        local = _stage_asset(value, 'image', job.work_dir, download=True)
    else:
        try:
            local = materialise_input(value, job.work_dir)
        except httpx.HTTPError:
            # Preserve MSR's enhancer fallback and handling of unused references.
            # A retained image can still be fetched when generation inputs are frozen.
            return value
    if archive_requests:
        archive_download(job, value, local)
    return local


def _process(job_id, params, workflow, settings, store, supervisor_fn, *, record_attempt=None, enhancer_request=None):
    try:
        job = store.get(job_id)
        metadata = dict(job.request_metadata['v3'])
        if params.get('image'):
            from PIL import Image, ImageOps
            # Output size follows the first frame; the last frame is cropped to match by the pipeline.
            for field, name in (('image', 'first_frame.png'), ('last_image', 'last_frame.png')):
                if not params.get(field):
                    continue
                source = Path(_stage_image(job, params[field], archive_requests=settings.archive_requests, frame=True))
                target = Path(job.work_dir) / name
                with Image.open(source) as image:
                    # Normalize EXIF orientation so both sizing and conditioning see the same pixels.
                    image = ImageOps.exif_transpose(image).convert('RGB')
                    if field == 'image':
                        params['width'], params['height'] = adaptive_dimensions(
                            metadata['resolution'], image.size,
                            divisor=128 if params.get('spatial_upscalings') == 2 else 64)
                    image.save(target, format='PNG')
                source.unlink()
                params[field] = str(target)
            metadata['dimensions'] = f"{params['width']}x{params['height']}"
        if 'reference_images' in params:
            params['reference_images'] = [_stage_image(job, value, archive_requests=settings.archive_requests) for value in params['reference_images']]
        if params.get('background_image'):
            params['background_image'] = _stage_image(job, params['background_image'], archive_requests=settings.archive_requests)
        for field in ('audio_ref1', 'audio_ref2'):
            if params.get(field):
                params[field] = _stage_asset(params[field], 'audio', job.work_dir)
        validated = workflow.parameters_class.model_validate(params)
        store.set_parameters(job_id, validated.model_dump(mode='json'))
        store.set_request_metadata(job_id, {'v3': metadata})
        if (validated.preprocess_prompt or getattr(validated, "auto_classify_background", False)) and preprocess.supports(workflow.name):
            preprocess_then_submit(job_id, workflow.name, validated.model_dump(mode='json'),
                                    settings=settings, job_store=store, workflow=workflow,
                                    supervisor_fn=supervisor_fn, record_attempt=record_attempt,
                                    enhancer_request=enhancer_request)
        else:
            store.set_stage(job_id, None)
            supervisor_fn().submit(store.get(job_id))
    except Exception as exc:
        store.mark_failed(job_id, str(exc))


@bp.errorhandler(LockNotAvailable)
@bp.errorhandler(QueryCanceled)
@bp.errorhandler(PoolTimeout)
def database_timeout(exc):
    current_app.logger.warning("Database timeout method=%s error=%s sqlstate=%s",
                               request.method, type(exc).__name__, exc.sqlstate)
    return error_response("Database temporarily busy, retry later",
                          type_="server_error", code="database_timeout", status=503)


@bp.post(TASKS)
def create_task():
    try:
        settings = current_app.extensions['settings']
        data = request.get_json()
        name, params, metadata, warnings = parse_request(data, settings)
        if settings.pool and settings.pool != name:
            return jsonify(error='workflow belongs to another pool'), 503
        workflow = current_app.extensions['workflow_registry'][name]
        # Save the original inputs at acceptance. Fetch and prepare media off-thread.
        validated = workflow.parameters_class.model_validate(params)
        store = current_app.extensions['job_store']
        durable = current_app.extensions.get("durable_queue")
        request_metadata = {'v3': metadata}
        trace = request.headers.get(PROMPT_TRACE_HEADER)
        if trace:
            request_metadata['prompt_trace_sha256'] = hashlib.sha256(trace.encode()).hexdigest()
        job = store.create(workflow_name=name, parameters=validated.model_dump(mode='json'),
                           **({"raw_parameters": params} if durable else {}),
                           output_root=settings.output_dir, request_metadata=request_metadata,
                           input_request=data)
        if not durable:
            store.set_stage(job.id, 'processing_queued')
            supervisor_fn = current_app.extensions['supervisor_fn']
            threading.Thread(target=_process,
                             args=(job.id, params, workflow, settings, store, supervisor_fn),
                             daemon=True, name=f'v3-{job.id}').start()
        body = dict(success=True, task_id=job.id, id=job.id, model=MODEL, **metadata,
                    message='Task queued. Poll GET ' + TASKS + '/<task_id> for status.')
        if metadata['workflow_type'] in ('T2V', 'I2V', 'FLI'):
            body.pop('msr_version', None)
        if warnings:
            body['warnings'] = warnings
        return jsonify(body), 200
    except (ValueError, BadRequest, UnsupportedMediaType) as exc:
        return jsonify(error=str(exc)), 400
    except (LockNotAvailable, QueryCanceled, PoolTimeout) as exc:
        return database_timeout(exc)
    except Exception:
        current_app.logger.exception('v3 task submission failed')
        return jsonify(error='Internal server error'), 500


_GPU_OOM = re.compile(
    r'\b(?:(?:CUDA|GPU) (?:out of memory|OOM)|CUDA error: out of memory|'
    r'CUDA_ERROR_OUT_OF_MEMORY|torch\.cuda\.OutOfMemoryError)\b',
    re.IGNORECASE,
)


def _public_task_error(error: dict[str, str] | None) -> dict[str, str]:
    error = error or {}
    code = str(error.get('code') or 'server_error')
    message = str(error.get('message') or 'generation failed')
    # Executors can store the CLI log tail under server_error. Keep it intact for diagnosis.
    if code == 'gpu_out_of_memory' or (code == 'server_error' and _GPU_OOM.search(message)):
        return {
            'code': 'gpu_out_of_memory',
            'message': 'Insufficient GPU memory. Please reduce the video resolution, '
                       'duration, or number of reference images and retry.',
        }
    return {'code': code, 'message': message}


@bp.get(TASKS + '/<task_id>')
def task_status(task_id):
    job = current_app.extensions['job_store'].get(task_id)
    if job is None:
        return jsonify(error=f'Task ID {task_id} not found'), 404
    status = {'queued': 'queued', 'in_progress': 'running', 'completed': 'succeeded', 'failed': 'failed'}[job.status]
    if status == 'queued':
        stage = job.stage or 'queued'
    elif status == 'running':
        stage = job.stage or 'stage_0'
    else:
        stage = status
    fps = int(job.parameters.get('fps') or 24)
    if job.workflow_name == 'dfr_high_quality':
        fps *= 2 ** job.parameters.get('temporal_upscalings', 0)
    body = dict(status=status, id=job.id, model=MODEL, progress=job.progress, framespersecond=fps,
                metadata={**job.request_metadata.get('v3', {}), 'stage': stage})
    if status == 'failed':
        body['error'] = _public_task_error(job.error)
    if status == 'succeeded':
        filename = job.id + '.mp4'
        base = current_app.extensions['settings'].public_base_url
        if base:
            url = f'{base}{OUTPUT_DOWNLOAD_PATH}{filename}'
        else:
            url = url_for('v3.download', filename=filename, _external=True)
        body.update(url=url, content={'video_url': url}, usage={'completion_tokens': 1, 'total_tokens': 1})
    expected = job.request_metadata.get('prompt_trace_sha256')
    trace = request.headers.get(PROMPT_TRACE_HEADER)
    if expected and trace and hmac.compare_digest(expected, hashlib.sha256(trace.encode()).hexdigest()):
        audit = job.request_metadata.get('prompt_preprocess') or {}
        if audit.get('enhanced_prompt') or audit.get('enhancement_fallback'):
            body['metadata']['prompt_preprocess'] = {
                'enhanced_prompt': audit.get('enhanced_prompt') or None,
                'enhancement_fallback': bool(audit.get('enhancement_fallback')),
            }
    response = jsonify(body)
    if expected:
        response.cache_control.no_store = True
    return response, 200


@bp.get(OUTPUT_DOWNLOAD_PATH + '<filename>')
def download(filename):
    if Path(filename).name != filename or not filename.endswith('.mp4'):
        return jsonify(error='file not found'), 404
    task_id = filename[:-4]
    job = current_app.extensions['job_store'].get(task_id)
    if job is None or job.status != 'completed':
        return jsonify(error='file not found'), 404
    path = (job.artifacts or {}).get('video_path') or os.path.join(job.output_dir, filename)
    if not os.path.isfile(path):
        return jsonify(error='file not found'), 404
    return send_file(path, mimetype='video/mp4', as_attachment=True, download_name=filename)


@bp.get('/health')
def health():
    return jsonify(status='ok', deployment_mode='native',
                   workflows=sorted(current_app.extensions['workflow_registry']))


@bp.get("/healthz")
def healthz():
    registry = current_app.extensions["workflow_registry"]
    supervisor = current_app.extensions.get("cluster_health")
    if supervisor is None and "local_health" in current_app.extensions:
        supervisor = current_app.extensions["local_health"]()
    if supervisor is None:
        # started without workers (e.g. unit test) — report minimally
        return jsonify({
            "ok": True,
            "workers": {},
            "queue_depth": {},
            "workflows": sorted(registry.keys()),
            "uptime_s": int(time.time() - current_app.extensions["started_at"]),
        }), 200
    states = supervisor.worker_states()
    ok = all(s != "dead" for s in states.values())
    queue_depths = supervisor.queue_depths()
    return jsonify({
        "ok": ok,
        "workers": {str(g): s for g, s in states.items()},
        "queue_depth": {str(g): d for g, d in queue_depths.items()},
        "workflows": sorted(registry.keys()),
        "uptime_s": int(time.time() - current_app.extensions["started_at"]),
    }), (200 if ok else 503)


@bp.get('/queue')
def queue():
    store = current_app.extensions['job_store']
    if current_app.extensions.get("durable_queue"):
        return jsonify(store.queue())
    jobs, _ = store.list(limit=100000)
    return jsonify(queue_running=[j.id for j in jobs if j.status == 'in_progress'],
                   queue_pending=[j.id for j in jobs if j.status == 'queued'])


@bp.post('/interrupt')
def interrupt():
    return jsonify(error='global interruption is not supported by the native worker supervisor'), 501


@bp.get('/api/v3/contents/generations/config')
def console_config():
    settings = current_app.extensions['settings']
    registry = current_app.extensions['workflow_registry']
    return jsonify(
        model=MODEL, console_reference_workflow=settings.reference_workflow,
        console_workflows=['ti2vid_two_stages', 'msr_two_stages', 'dfr_high_quality'],
        first_frame_workflows=['ti2vid_two_stages', 'dfr_high_quality'],
        last_frame_workflows=['ti2vid_two_stages'],
        console_advanced_defaults=console_advanced_defaults(settings),
        data=[{'id': name, 'display_name': wf.display_name} for name, wf in registry.items()],
        dimensions={resolution: {ratio: dimensions(resolution, ratio) for ratio in
                    ('16:9', '9:16', '4:3', '3:4', '1:1')}
                    for resolution in ('480p', '720p', '1080p')},
    )
