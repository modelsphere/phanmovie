# Phanmovie V3 API

示例使用本地服务。先运行 `export BASE_URL=http://127.0.0.1:8000`。通过 Router 调用时可改用端口 8080。示例域名和任务 ID 供说明格式使用，请换成实际素材地址和创建任务返回的 ID。

## 接口列表

1. `POST /api/v3/contents/generations/tasks` — 异步提交视频生成任务

2. `GET /api/v3/contents/generations/tasks/{task_id}` — 查询任务状态和结果

3. `GET /download/output/{task_id}.mp4` — 下载生成的视频

4. `GET /api/v3/contents/generations/config` — 查询工作流和默认参数

5. `GET /health` — 健康检查

## 异步提交视频生成任务

### 接口说明

提交成功后立即返回 `task_id`。素材处理和视频生成在后台执行，使用 `task_id` 查询结果。

```Plain
POST /api/v3/contents/generations/tasks
```

### 请求头

| Header         | 是否必填 | 说明               |
| -------------- | -------- | ------------------ |
| `Content-Type` | 是       | `application/json` |
| `Authorization` | 取决于入口网关 | 仅在自行部署的网关要求时附加。默认 Router 和 Service 不校验外部 API 密钥 |

### 模型与输入约束

`model` 固定为 `phan-m1`。`workflow` 可以省略，按输入素材选择。

| 生成方式       | 工作流              | 支持的输入                       | 选择方式                             |
| -------------- | ------------------- | -------------------------------- | ------------------------------------ |
| 两阶段生成     | `ti2vid_two_stages` | 文本、首帧、首尾帧               | 文本、首帧和首尾帧请求的默认工作流   |
| DFR 生成       | `dfr_high_quality`  | 文本、首帧                       | 显式指定，可设置空间和时间放大轮数   |
| DFR 参考生成   | `dfr_msr`           | 主体参考图或背景图，可配参考音频 | 参考生成的默认工作流，也可显式指定   |
| 两阶段参考生成 | `msr_two_stages`    | 主体参考图或背景图，可配参考音频 | 显式指定，或由服务设为默认参考工作流 |

- 首帧、尾帧各最多 1 张。尾帧必须配首帧。首尾帧同时提供时，提示词可省略。首帧和尾帧均不能与主体图、背景图或参考音频混用。
- 参考生成最多使用 4 张主体图、1 张背景图和 2 段音频。自动识别背景时可传 5 张候选图。第 1、2 段音频分别绑定第 1、2 张主体图。
- JSON 请求体上限为 32 MiB。每个 Base64 素材解码后、每张通过 URL 下载的首帧或尾帧图片均不得超过 24 MiB。

### JSON 请求参数

| 字段               | 类型              | 是否必填 | 说明                                                      | 取值或默认值                                                                    |
| ------------------ | ----------------- | -------- | --------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `model`            | string            | 是       | 模型名称                                                  | `phan-m1`                                                                 |
| `content`          | array             | 是       | 每段文本、每张图、每段音频各占一个对象                    | 至少 1 项                                                                       |
| `workflow`         | string            | 否       | 指定生成工作流                                            | 上表四种名称。省略时自动选择                                                    |
| `resolution`       | string            | 否       | 目标短边。输出宽高均不超过 1920 像素                      | `256p`～`1920p`，默认 `768p`                                                    |
| `ratio`            | string            | 否       | 视频宽高比                                                | 默认 `16:9`，可传 `9:16`、`1:1` 等正整数比例。有首帧时只接受 `adaptive`，可省略 |
| `duration`         | number            | 否       | 视频时长，单位为秒，小数向下取整                          | ≥ 1，默认 5                                                                     |
| `fps`              | integer           | 否       | 基础帧率                                                  | 1～60，默认 24                                                                  |
| `seed`             | integer 或 `null` | 否       | 随机种子                                                  | 0 至 2^63 − 1。省略或传 `null` 时由工作流决定                                   |
| `use_lora`         | string 或 `null`  | 否       | 风格 LoRA 名称                                            | 默认 `phanmovie`，传 `null` 关闭                                                |
| `background_image` | string 或 `null`  | 否       | 指定背景图或跳过自动识别。已在 `content` 中指定背景时省略 | 素材地址、Base64 或 `skipped`。有主体图且未指定背景时默认自动识别               |
| `msr_version`      | string            | 否       | 参考素材协议版本                                          | `v1`（默认）、`v2`                                                              |
| `parameters`       | object            | 否       | 高级生成参数                                              | 默认 `{}`                                                                       |

#### `content` 中每个对象的字段

| 字段        | 类型             | 是否必填                     | 说明                                                   | 取值或默认值                                                                                                                                            |
| ----------- | ---------------- | ---------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `type`      | string           | 是                           | 这一项提供什么内容。填写与 `type` 同名的字段来传入内容 | `text`（文本）、`image_url`（图片）、`audio_url`（音频）                                                                                                |
| `role`      | string           | 否                           | 这张图或这段音频如何用于生成。文本项省略               | 图片可填 `first_frame`（首帧）、`last_frame`（尾帧）、`reference_image`（主体参考图，默认）、`background_image`（背景图）。音频默认为 `reference_audio` |
| `text`      | string           | `type` 为 `text` 时必填      | 描述要生成的画面。多段文本按换行拼接                   | 非空提示词，最多 400,000 字符。首尾帧任务可省略整个文本项                                                                                               |
| `image_url` | object 或 string | `type` 为 `image_url` 时必填 | 一张图片                                               | 含 `url` 字段的对象，或直接传素材字符串                                                                                                                 |
| `audio_url` | object 或 string | `type` 为 `audio_url` 时必填 | 一段音频                                               | 含 `url` 字段的对象，或直接传素材字符串                                                                                                                 |
| `url`       | string           | 使用对象写法时必填           | 位于 `image_url` 或 `audio_url` 对象内                 | HTTP(S) 地址、Base64 Data URL 或原始 Base64                                                                                                             |

#### `parameters` 中的字段

以下字段均可选。普通两阶段指 `ti2vid_two_stages`，参考两阶段指 `msr_two_stages`。

| 字段                       | 类型             | 说明                                                                             | 取值或默认值                                                |
| -------------------------- | ---------------- | -------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `preprocess_prompt`        | boolean          | 是否预处理提示词。要同时跳过参考图背景识别，顶层 `background_image` 传 `skipped` | 默认 `true`                                                 |
| `enhance_prompt`           | boolean          | 是否启用模型内提示词增强，适用于普通两阶段、参考两阶段和 `dfr_msr`               | 默认 `false`                                                |
| `negative_prompt`          | string           | 普通两阶段和参考两阶段的反向提示词                                               | 默认使用工作流预设                                          |
| `num_inference_steps`      | integer          | 普通两阶段和参考两阶段的第一阶段采样步数                                         | 默认 30                                                     |
| `video_cfg`                | number           | 视频 CFG 引导强度                                                                | 普通两阶段和参考两阶段默认均为 3                            |
| `audio_cfg`                | number           | 音频 CFG 引导强度                                                                | 普通两阶段和参考两阶段默认均为 7                            |
| `video_stg`                | number           | 视频 STG 引导强度                                                                | 普通两阶段默认 1，参考两阶段默认 0                          |
| `audio_stg`                | number           | 音频 STG 引导强度                                                                | 普通两阶段默认 1，参考两阶段默认 0                          |
| `video_rescale`            | number           | 视频引导重缩放系数                                                               | 普通两阶段默认 0.7，参考两阶段默认 0                        |
| `audio_rescale`            | number           | 音频引导重缩放系数                                                               | 普通两阶段默认 0.7，参考两阶段默认 0                        |
| `last_image_strength`      | number           | 首尾帧生成的尾帧约束强度                                                         | 0～1，默认 0.7                                              |
| `reference_frames`         | integer          | 两个参考工作流的参考帧数                                                         | 25 或 33，默认 33                                           |
| `reference_strength` | number | 两个参考工作流的图片参考强度 | 固定为 1，传入其他数值仍按 1 处理 |
| `audio_reference_strength` | number           | 音频参考强度                                                                     | 0～1，默认 1                                                |
| `msr_stage_2` | number 或 `null` | `dfr_msr` 第二阶段参考控制 | 0 关闭，正值启用全强度图片参考并按该值缩放音频参考强度。范围 0～1，省略或传 `null` 时使用服务端配置，默认 0 |
| `spatial_upscalings`       | integer          | 空间放大轮数                                                                     | `dfr_high_quality` 取 1（默认）或 2，`dfr_msr` 固定为 1     |
| `temporal_upscalings`      | integer          | 时间放大轮数，每轮使输出帧率翻倍                                                 | `dfr_high_quality` 取 0（默认）、1 或 2，`dfr_msr` 固定为 0 |

### 首帧生成（图片 URL）

`BASE_URL` 为服务地址。请将图片 URL 替换为服务可访问的地址。

```Bash
curl --location "${BASE_URL}/api/v3/contents/generations/tasks" \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "model": "phan-m1",
    "content": [
      {"type": "text", "text": "帆船缓缓驶离码头。"},
      {"type": "image_url", "role": "first_frame", "image_url": {"url": "https://example.org/first.jpg"}}
    ],
    "ratio": "adaptive"
  }'
```

### 首帧生成（Base64 图片）

读取本地 `first.jpg`，并将图片的 Base64 编码写入请求体。

```Bash
IMAGE_BASE64=$(base64 < first.jpg | tr -d '\r\n')
curl --location "${BASE_URL}/api/v3/contents/generations/tasks" \
  -H 'Content-Type: application/json' --data-binary @- <<JSON
{
  "model": "phan-m1",
  "content": [
    {"type": "text", "text": "帆船缓缓驶离码头。"},
    {"type": "image_url", "role": "first_frame", "image_url": {"url": "data:image/jpeg;base64,${IMAGE_BASE64}"}}
  ]
}
JSON
```

### 文本生成视频

```Bash
curl --location "${BASE_URL}/api/v3/contents/generations/tasks" \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "model": "phan-m1",
    "content": [{"type": "text", "text": "两只猫穿过草地，镜头缓慢跟随。"}],
    "resolution": "720p", "ratio": "16:9", "duration": 5
  }'
```

### 多主体参考生成（图片和音频）

示例将第一段参考音频绑定到第一张主体图。

```Bash
curl --location "${BASE_URL}/api/v3/contents/generations/tasks" \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "model": "phan-m1", "workflow": "dfr_msr",
    "content": [
      {"type": "text", "text": "Image1 中的人面向镜头，用 Audio1 的声音打招呼。"},
      {"type": "image_url", "role": "reference_image", "image_url": {"url": "https://example.org/person.jpg"}},
      {"type": "audio_url", "role": "reference_audio", "audio_url": {"url": "https://example.org/voice.wav"}}
    ],
    "background_image": "skipped"
  }'
```

### 成功响应

文本示例返回 HTTP 200。

```JSON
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

| 字段            | 类型             | 说明                                                                         |
| --------------- | ---------------- | ---------------------------------------------------------------------------- |
| `success`       | boolean          | 受理成功时为 `true`                                                          |
| `task_id`       | string           | 任务 ID，用于查询状态和结果                                                  |
| `id`            | string           | 与 `task_id` 相同                                                            |
| `model`         | string           | 模型标识 `phan-m1`                                                     |
| `workflow`      | string           | 实际选中的工作流                                                             |
| `workflow_type` | string           | `T2V`（文本）、`I2V`（首帧）、`FLI`（首尾帧）、`MSR_V1` 或 `MSR`（参考生成） |
| `resolution`    | string           | 请求的目标短边                                                               |
| `ratio`         | string           | 请求的宽高比                                                                 |
| `dimensions`    | string 或 `null` | 实际宽x高。首帧或首尾帧任务在素材处理完成前为 `null`                         |
| `duration`      | integer          | 接受的视频时长，单位为秒                                                     |
| `msr_version`   | string           | 仅参考生成受理时返回，`v1` 对应 `MSR_V1`，`v2` 对应 `MSR`                    |
| `message`       | string           | 查询任务的提示信息                                                           |
| `warnings`      | string 数组      | 有警告时返回，例如多余参考素材被截断                                         |

### 异常响应

参数错误返回 HTTP 400。以下是首帧请求传入固定宽高比时的响应。

```JSON
{"error": "first_frame requires ratio=adaptive"}
```

| 字段    | 类型   | 说明                          |
| ------- | ------ | ----------------------------- |
| `error` | string | HTTP 400 时返回的参数错误详情 |

| HTTP 状态 | 说明                                                         |
| --------- | ------------------------------------------------------------ |
| 400       | 请求格式、字段值或素材组合无效，`error` 为错误详情           |
| 413       | 请求体超过 32 MiB                                            |
| 500       | 服务端处理失败                                               |
| 502       | 提交过程中通信中断。任务可能已受理，重复提交可能创建多个任务 |
| 503 | 工作流暂不可用，或数据库暂时繁忙 |

提交或查询任务时，如果等待数据库连接、锁或 SQL 执行超时，接口返回 HTTP 503，`error.code` 为 `database_timeout`。请稍后重试。该响应表示本次请求未能正常完成，不能据此判断已有任务是否失败。

## 查询任务状态和结果

### 接口说明

使用提交响应中的 `task_id` 查询进度、失败原因或下载地址。

```Plain
GET /api/v3/contents/generations/tasks/{task_id}
```

任务默认从创建时起保留 24 小时。长期请求归档默认关闭，启用后的数据范围见 [环境变量说明](env.md)。

需要记录提示词改写时，客户端在提交任务的 POST 请求头 `X-Phanmovie-Prompt-Trace` 中发送自行生成的随机值，查询该任务时携带同一请求头。改写结束后，响应的 `metadata.prompt_preprocess` 包含 `enhanced_prompt` 和布尔值 `enhancement_fallback`。回退到原提示词时，后者为 `true`，改写文本为 `null`。常规轮询以及改写尚未完成时的响应省略该对象。

### 请求示例

```Bash
curl --location "${BASE_URL}/api/v3/contents/generations/tasks/${TASK_ID}"
```

将 `TASK_ID` 替换为提交响应中的 `task_id`。

### 状态流转

- `queued -> running -> succeeded`

- `queued -> running -> failed`

- `queued -> failed`

| 任务所处阶段 | `status` | `metadata.stage` |
|---|---|---|
| 已受理，等待预处理或正在准备素材 | `queued` | `processing_queued` |
| 正在调用提示词增强接口 | `queued` | `preprocessing` |
| 预处理完成，等待 GPU 执行 | `queued` | `queued` |
| 已开始执行，尚未上报细分阶段 | `running` | `stage_0` |
| 第一阶段生成 | `running` | `stage_1` |
| 第二阶段生成 | `running` | `stage_2` |
| 音视频解码 | `running` | `decode` |
| 校验输出的 MP4 | `running` | `validating` |
| 任务成功，可下载视频 | `succeeded` | `succeeded` |
| 任务失败，可读取 `error` | `failed` | `failed` |

### 任务执行成功

HTTP 200。

```JSON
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

### 任务执行失败

查询已受理的失败任务仍返回 HTTP 200。例如，图片 Base64 解码失败时，响应包含以下字段。

```JSON
{
  "id": "vid_0123456789abcdef01234567",
  "status": "failed",
  "framespersecond": 24,
  "metadata": {"stage": "failed"},
  "error": {"code": "server_error", "message": "invalid image base64 payload"}
}
```

GPU 显存不足时，`status` 和 `metadata.stage` 均为 `failed`。客户端可通过 `error.code` 识别此类失败，提示用户降低分辨率、缩短视频时长或减少参考图数量后重新提交。查询接口返回以下 `error` 对象，异常堆栈和显存用量仅保留在服务端。

```json
{
  "code": "gpu_out_of_memory",
  "message": "Insufficient GPU memory. Please reduce the video resolution, duration, or number of reference images and retry."
}
```

### 任务不存在或已清理

HTTP 404。

```JSON
{"error": "Task ID vid_0123456789abcdef01234567 not found"}
```

### 响应字段

| 字段                | 类型             | 说明                                                           |
| ------------------- | ---------------- | -------------------------------------------------------------- |
| `id`                | string           | 任务 ID                                                        |
| `model`             | string           | 模型标识                                                       |
| `status`            | string           | `queued`、`running`、`succeeded`、`failed`                     |
| `progress`          | integer          | 进度，范围 0～100。是否成功以 `status` 为准                    |
| `framespersecond`   | integer          | 视频的目标播放帧率，所有阶段均返回。默认 24，DFR 每轮时间倍帧将播放帧率翻倍 |
| `metadata`          | object           | 包含工作流、输入类型、分辨率、比例、实际尺寸和时长             |
| `metadata.stage`    | string           | 当前处理阶段，取值见上方状态流转表                             |
| `content.video_url` | string           | 成功时返回的 MP4 绝对下载地址                                  |
| `url`               | string           | 成功时返回，与 `content.video_url` 相同                        |
| `usage`             | object           | 成功时返回，`completion_tokens` 和 `total_tokens` 均为占位值 1 |
| `error.code`        | string           | 任务失败时返回的错误码                                         |
| `error.message`     | string           | 任务失败时返回的错误详情                                       |

## 下载生成的视频

```Plain
GET /download/output/{task_id}.mp4
```

将 `VIDEO_URL` 设为查询响应中的完整 `content.video_url`。在视频保留期内，持有该链接的人可以直接下载 MP4。

```Bash
curl --fail "${VIDEO_URL}" --output result.mp4
```

**下载约束**

- 完整下载返回 HTTP 200，文件类型为 `video/mp4`。

- 有效的 `Range` 请求返回 HTTP 206。

- 任务未成功、已清理或文件不存在时返回 HTTP 404。

## 查询工作流和默认参数

```Plain
GET /api/v3/contents/generations/config
```

### 请求示例

```Bash
curl --location "${BASE_URL}/api/v3/contents/generations/config"
```

### 成功响应

HTTP 200。以下为工作流相关字段节选。

```JSON
{
  "model": "phan-m1",
  "console_reference_workflow": "dfr_msr",
  "first_frame_workflows": ["ti2vid_two_stages", "dfr_high_quality"],
  "last_frame_workflows": ["ti2vid_two_stages"]
}
```

| 字段                         | 类型   | 说明                                                                |
| ---------------------------- | ------ | ------------------------------------------------------------------- |
| `model`                      | string | 模型标识                                                            |
| `data`                       | array  | 已注册工作流，每项包含 `id` 和 `display_name`                       |
| `console_reference_workflow` | string | 省略 `workflow` 时使用的参考工作流，默认 `dfr_msr`                  |
| `console_workflows`          | array  | 控制台可选工作流名称                                                |
| `first_frame_workflows`      | array  | 支持首帧输入的工作流名称                                            |
| `last_frame_workflows`       | array  | 支持首尾帧输入的工作流名称                                          |
| `console_advanced_defaults`  | object | 按工作流名称索引的高级参数预设                                      |
| `dimensions`                 | object | 按分辨率和比例索引的 [宽, 高]，如 `720p` 的 `16:9` 对应 [1280, 704] |

## 健康检查

```Plain
GET /health
```

```Bash
curl --location "${BASE_URL}/health"
```

服务可响应时返回 HTTP 200，`workflows` 列出已注册工作流。

```JSON
{
  "status": "ok",
  "deployment_mode": "native",
  "workflows": ["dfr_high_quality", "dfr_msr", "msr_two_stages", "ti2vid_two_stages"]
}
```
