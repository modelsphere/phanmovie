# Phanmovie V3 API

Run `export BASE_URL=http://127.0.0.1:8000` to call the Server directly. Use port `8080` for the Router. Replace the sample filenames with local files and use the task ID returned by your own request.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/v3/contents/generations/tasks` | [Submit a video generation task](#submit-a-video-generation-task) |
| GET | `/api/v3/contents/generations/tasks/{task_id}` | [Check task status and results](#check-task-status-and-results) |
| GET | `/download/output/{task_id}.mp4` | [Download a video](#download-a-video) |
| GET | `/api/v3/contents/generations/config` | [List workflows and defaults](#list-workflows-and-defaults) |
| GET | `/health` | [Check service health](#check-service-health) |

## Submit a video generation task

```text
POST /api/v3/contents/generations/tasks
```

The Server returns a `task_id` as soon as it accepts the task. Media processing and video generation run in the background. Poll the task ID for progress and results.

### Request headers

| Header | Required | Value |
| --- | --- | --- |
| `Content-Type` | Yes | `application/json` |
| `Authorization` | Depends on the gateway | Supply the credentials your gateway requires. The Router and Server do not check external API keys by default. |

### Model and input constraints

Set `model` to `phan-m1`. If you omit `workflow`, the service selects a workflow based on the input media.

| Mode | Workflow | Supported inputs | Selection |
| --- | --- | --- | --- |
| Two-stage | `ti2vid_two_stages` | Text, first frame, or first and last frames | Default for text and keyframes |
| DFR | `dfr_high_quality` | Text or first frame | Select explicitly to control spatial and temporal upscaling |
| DFR reference | `dfr_msr` | Subject or background images, optional audio | Default for reference generation |
| Two-stage reference | `msr_two_stages` | Subject or background images, optional audio | Select explicitly or configure as the server's default reference workflow |

- Supply at most one first frame and one last frame. A last frame requires a first frame. With both frames, the prompt is optional. Keyframes cannot be combined with subject images, a background image or reference audio.
- Reference generation accepts up to four subject images, one background image and two audio clips. For automatic background detection, you can provide five candidate images. Audio clips one and two pair with subject images one and two respectively.
- **Images and audio must be Base64-encoded.** Use raw Base64 or a string beginning with `data:<MIME>;base64,`. The field names `image_url`, `audio_url` and nested `url` are retained for compatibility. The same encoding rules apply to the top-level `background_image`.
- If a source is remote, download and encode it in the client or an upstream gateway. Media URLs and malformed Base64 return HTTP 400 before the service creates a task. The service checks image contents in the background.
- The JSON body is limited to 32 MiB, including Base64 overhead. Each decoded asset must be at most 24 MiB.

### JSON request fields

| Field | Type | Required | Description and defaults |
| --- | --- | --- | --- |
| `model` | string | Yes | Use `phan-m1`. |
| `content` | array | Yes | At least one item. Use a separate object for each text segment, image and audio clip. |
| `workflow` | string | No | One of the four workflows above. Omit to select automatically. |
| `resolution` | string | No | Target short side, `256p` to `1920p`. Defaults to `768p`. Neither output dimension exceeds 1920 pixels. |
| `ratio` | string | No | Positive integer ratio such as `16:9` (default), `9:16` or `1:1`. With a first frame, omit this field or set it to `adaptive`. |
| `duration` | number | No | Duration in seconds, rounded down. Minimum 1, default 5. |
| `fps` | integer | No | Base frame rate from 1 to 60. Defaults to 24. |
| `seed` | integer or `null` | No | From 0 to 2^63 − 1. Omit or pass `null` to let the workflow choose. |
| `use_lora` | string or `null` | No | Style LoRA name. Defaults to `phanmovie`. Pass `null` to disable it. |
| `background_image` | string or `null` | No | Base64 image or `skipped` to bypass automatic detection. Omit if supplied in `content`. With subject images and no explicit background, detection runs by default. |
| `msr_version` | string | No | Reference media protocol, `v1` (default) or `v2`. |
| `parameters` | object | No | Advanced generation settings. Defaults to `{}`. |

#### Content items

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `type` | string | Yes | `text`, `image_url` or `audio_url`. Put the payload in the field with the same name. |
| `role` | string | No | Images accept `first_frame`, `last_frame`, `reference_image` (default) or `background_image`. Audio defaults to `reference_audio`. Omit for text. |
| `text` | string | For `text` | A nonempty prompt of up to 400,000 characters. Multiple segments are joined with newlines. You may omit the text item when supplying both keyframes. |
| `image_url` | object or string | For `image_url` | A Base64 image string or an object containing a `url` field. |
| `audio_url` | object or string | For `audio_url` | A Base64 audio string or an object containing a `url` field. |
| `url` | string | For object payloads | Base64 data inside `image_url` or `audio_url`, optionally prefixed with `data:<MIME>;base64,`. |

#### Advanced parameters

All fields in `parameters` are optional. The two-stage workflows are `ti2vid_two_stages` (standard) and `msr_two_stages` (reference).

| Field | Type | Purpose | Values and defaults |
| --- | --- | --- | --- |
| `preprocess_prompt` | boolean | Accepted for compatibility. The Server always rewrites the prompt, even when this is `false`. Set `background_image` to `skipped` to skip only background detection. | `true` |
| `enhance_prompt` | boolean | Controls additional in-model enhancement for both two-stage workflows and `dfr_msr`. This is independent of the required Server rewrite. | `false` |
| `negative_prompt` | string | Negative prompt for both two-stage workflows | Workflow preset |
| `num_inference_steps` | integer | First-stage sampling steps for both two-stage workflows | 30 |
| `video_cfg` | number | Video CFG guidance strength | 3 for both two-stage workflows |
| `audio_cfg` | number | Audio CFG guidance strength | 7 for both two-stage workflows |
| `video_stg` | number | Video STG guidance strength | Standard 1, reference 0 |
| `audio_stg` | number | Audio STG guidance strength | Standard 1, reference 0 |
| `video_rescale` | number | Video guidance rescaling | Standard 0.7, reference 0 |
| `audio_rescale` | number | Audio guidance rescaling | Standard 0.7, reference 0 |
| `last_image_strength` | number | Influence of the last frame in a two-keyframe request | 0 to 1, default 0.7 |
| `reference_frames` | integer | Reference frame count for either reference workflow | 25 or 33, default 33 |
| `reference_strength` | number | Image reference strength for either reference workflow | Fixed at 1. Other values are treated as 1. |
| `audio_reference_strength` | number | Audio reference strength | 0 to 1, default 1 |
| `msr_stage_2` | number or `null` | Second-stage reference control for `dfr_msr`. Zero disables references. A positive value enables full-strength image references and scales audio reference strength. | 0 to 1. Omit or pass `null` to use the server setting, which defaults to 0. |
| `spatial_upscalings` | integer | Spatial upscaling passes | `dfr_high_quality` accepts 1 (default) or 2. `dfr_msr` uses 1. |
| `temporal_upscalings` | integer | Temporal upscaling passes. Each pass doubles output frame rate. | `dfr_high_quality` accepts 0 (default), 1 or 2. `dfr_msr` uses 0. |

### Generate from a first frame

This example reads `first.jpg` and sends the image as Base64.

```bash
IMAGE_BASE64=$(base64 < first.jpg | tr -d '\r\n')
curl --location "${BASE_URL}/api/v3/contents/generations/tasks" \
  -H 'Content-Type: application/json' --data-binary @- <<JSON
{
  "model": "phan-m1",
  "content": [
    {"type": "text", "text": "A sailboat slowly leaves the dock."},
    {"type": "image_url", "role": "first_frame", "image_url": {"url": "data:image/jpeg;base64,${IMAGE_BASE64}"}}
  ]
}
JSON
```

### Generate from text

```bash
curl --location "${BASE_URL}/api/v3/contents/generations/tasks" \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "model": "phan-m1",
    "content": [{"type": "text", "text": "The camera slowly follows two cats across a meadow."}],
    "resolution": "720p", "ratio": "16:9", "duration": 5
  }'
```

### Generate with subject and audio references

This example reads `person.jpg` and `voice.wav` and pairs the first audio clip with the first subject image.

```bash
IMAGE_BASE64=$(base64 < person.jpg | tr -d '\r\n')
AUDIO_BASE64=$(base64 < voice.wav | tr -d '\r\n')
curl --location "${BASE_URL}/api/v3/contents/generations/tasks" \
  -H 'Content-Type: application/json' --data-binary @- <<JSON
{
  "model": "phan-m1", "workflow": "dfr_msr",
  "content": [
    {"type": "text", "text": "The person in Image1 faces the camera and says hello in the voice from Audio1."},
    {"type": "image_url", "role": "reference_image", "image_url": "data:image/jpeg;base64,${IMAGE_BASE64}"},
    {"type": "audio_url", "role": "reference_audio", "audio_url": "data:audio/wav;base64,${AUDIO_BASE64}"}
  ],
  "background_image": "skipped"
}
JSON
```

### Successful submission

The text example returns HTTP 200.

```json
{
  "success": true,
  "task_id": "vid_0123456789abcdef01234567",
  "id": "vid_0123456789abcdef01234567",
  "model": "phan-m1",
  "workflow": "ti2vid_two_stages",
  "workflow_type": "T2V",
  "resolution": "720p", "ratio": "16:9", "dimensions": "1280x704", "duration": 5,
  "message": "Task queued. Poll GET /api/v3/contents/generations/tasks/<task_id> for status."
}
```

| Field | Type | Description |
| --- | --- | --- |
| `success` | boolean | `true` when the service accepts the task |
| `task_id` | string | ID to poll for status and results |
| `id` | string | Alias of `task_id` |
| `model` | string | Model ID, `phan-m1` |
| `workflow` | string | Selected workflow |
| `workflow_type` | string | `T2V` for text, `I2V` for a first frame, `FLI` for both keyframes, `MSR_V1` or `MSR` for references |
| `resolution` | string | Requested short side |
| `ratio` | string | Requested aspect ratio |
| `dimensions` | string or `null` | Actual width × height. For keyframes, remains `null` until media processing finishes. |
| `duration` | integer | Accepted duration in seconds |
| `msr_version` | string | Present for reference tasks only. `v1` maps to `MSR_V1` and `v2` to `MSR`. |
| `message` | string | Polling instructions |
| `warnings` | array of strings | Optional warnings, for example when excess reference inputs were dropped |

### Submission errors

Invalid parameters return HTTP 400. A first frame with a fixed aspect ratio produces the following response.

```json
{"error": "first_frame requires ratio=adaptive"}
```

| HTTP status | Meaning |
| --- | --- |
| 400 | Invalid request format, field value or media combination. The `error` string explains the problem. |
| 413 | Request body exceeds 32 MiB. |
| 500 | Server processing failed. |
| 502 | Communication failed during submission. The task may already exist. Resubmitting can create duplicates. |
| 503 | Workflow unavailable or database temporarily busy. |

If acquiring a database connection, waiting for a lock or running SQL times out during submission or polling, the API returns HTTP 503 with `error.code` set to `database_timeout`. Retry later. A timeout alone does not establish whether an existing task failed.

## Check task status and results

```text
GET /api/v3/contents/generations/tasks/{task_id}
```

Set `TASK_ID` to the `task_id` from the submission response.

```bash
curl --location "${BASE_URL}/api/v3/contents/generations/tasks/${TASK_ID}"
```

Tasks expire 24 hours after creation by default. Request archiving is enabled by default and archived inputs expire independently of the task. See [retention and archive settings](env.md#service-settings).

### Prompt rewriting

Every V3 task needs a valid rewrite before GPU execution. If an enhancer returns `[NSFW]`, the Server stops immediately without trying another model. If no enhancer is configured or all attempts fail, the task also fails before GPU submission. Polling returns `status: failed`, `error.code: server_error` and the message `输入内容不合法，请修改提示词后重试` in all of these cases. This message alone cannot distinguish a refusal from an unavailable enhancer.

To trace a rewrite, generate a random value and send it in `X-Phanmovie-Prompt-Trace` on both submission and subsequent polls. A successful rewrite includes `metadata.prompt_preprocess.enhanced_prompt` and sets `enhancement_fallback` to `false`. Ordinary polls and failed rewrites omit `metadata.prompt_preprocess`.

### Task lifecycle

A queued task can start running or fail before execution. Running tasks finish with `succeeded` or `failed`.

| Phase | `status` | `metadata.stage` |
| --- | --- | --- |
| Accepted, awaiting preprocessing or preparing media | `queued` | `processing_queued` |
| Calling the prompt enhancement service | `queued` | `preprocessing` |
| Ready for GPU execution | `queued` | `queued` |
| Execution started, detailed stage pending | `running` | `stage_0` |
| First generation stage | `running` | `stage_1` |
| Second generation stage | `running` | `stage_2` |
| Decoding audio and video | `running` | `decode` |
| Validating the output MP4 | `running` | `validating` |
| Video ready for download | `succeeded` | `succeeded` |
| Task failed, see `error` | `failed` | `failed` |

### Completed task

A successful query returns HTTP 200.

```json
{
  "id": "vid_0123456789abcdef01234567",
  "model": "phan-m1", "status": "succeeded", "progress": 100, "framespersecond": 24,
  "metadata": {
    "workflow": "ti2vid_two_stages", "workflow_type": "T2V", "msr_version": "v1",
    "resolution": "720p", "ratio": "16:9", "dimensions": "1280x704", "duration": 5, "stage": "succeeded"
  },
  "content": {"video_url": "https://video.example.org/video-demo/download/output/vid_0123456789abcdef01234567.mp4"},
  "url": "https://video.example.org/video-demo/download/output/vid_0123456789abcdef01234567.mp4",
  "usage": {"completion_tokens": 1, "total_tokens": 1}
}
```

### Failed task

A query for an accepted task that failed also returns HTTP 200. The following excerpt shows a first frame with an unsupported aspect ratio.

```json
{
  "id": "vid_0123456789abcdef01234567",
  "status": "failed",
  "framespersecond": 24,
  "metadata": {"stage": "failed"},
  "error": {"code": "server_error", "message": "first-frame aspect ratio cannot fit the backend size limits"}
}
```

When GPU memory runs out, both `status` and `metadata.stage` are `failed`. Check `error.code` and ask the user to reduce resolution, duration or the number of reference images before resubmitting. The response includes the following `error` object. Stack traces and memory usage remain on the server.

```json
{
  "code": "gpu_out_of_memory",
  "message": "Insufficient GPU memory. Please reduce the video resolution, duration, or number of reference images and retry."
}
```

### Missing or expired task

The service returns HTTP 404.

```json
{"error": "Task ID vid_0123456789abcdef01234567 not found"}
```

### Response fields

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | Task ID |
| `model` | string | Model ID |
| `status` | string | `queued`, `running`, `succeeded` or `failed` |
| `progress` | integer | Progress from 0 to 100. Use `status` to determine success. |
| `framespersecond` | integer | Target playback rate, present at all stages. Defaults to 24. Each DFR temporal upscaling pass doubles it. |
| `metadata` | object | Workflow, input type, resolution, ratio, actual dimensions and duration |
| `metadata.stage` | string | Current [processing stage](#task-lifecycle) |
| `content.video_url` | string | Absolute MP4 download URL on success |
| `url` | string | Alias of `content.video_url` on success |
| `usage` | object | Returned on success. Both `completion_tokens` and `total_tokens` are placeholders set to 1. |
| `error.code` | string | Error code on failure |
| `error.message` | string | Failure details |

## Download a video

```text
GET /download/output/{task_id}.mp4
```

Set `VIDEO_URL` to the full `content.video_url` returned by the status query. By default, anyone with the link can download the MP4 while it is retained.

```bash
curl --fail "${VIDEO_URL}" --output result.mp4
```

- A full download returns HTTP 200 with content type `video/mp4`.
- A valid `Range` request returns HTTP 206.
- Unfinished or failed tasks, expired tasks and missing files return HTTP 404.

## List workflows and defaults

```text
GET /api/v3/contents/generations/config
```

```bash
curl --location "${BASE_URL}/api/v3/contents/generations/config"
```

The following excerpt shows workflow fields in an HTTP 200 response.

```json
{
  "model": "phan-m1",
  "console_reference_workflow": "dfr_msr",
  "first_frame_workflows": ["ti2vid_two_stages", "dfr_high_quality"],
  "last_frame_workflows": ["ti2vid_two_stages"]
}
```

| Field | Type | Description |
| --- | --- | --- |
| `model` | string | Model ID |
| `data` | array | Registered workflows, each with `id` and `display_name` |
| `console_reference_workflow` | string | Reference workflow used when `workflow` is omitted. Defaults to `dfr_msr`. |
| `console_workflows` | array | Workflow names available in the console |
| `first_frame_workflows` | array | Workflows that accept a first frame |
| `last_frame_workflows` | array | Workflows that accept both keyframes |
| `console_advanced_defaults` | object | Advanced parameter presets by workflow name |
| `dimensions` | object | Width and height indexed by resolution and aspect ratio. For example, `720p` at `16:9` maps to `[1280, 704]`. |

## Check service health

```text
GET /health
```

```bash
curl --location "${BASE_URL}/health"
```

A responsive service returns HTTP 200 and lists registered workflows in `workflows`.

```json
{
  "status": "ok",
  "deployment_mode": "native",
  "workflows": ["dfr_high_quality", "dfr_msr", "msr_two_stages", "ti2vid_two_stages"]
}
```
