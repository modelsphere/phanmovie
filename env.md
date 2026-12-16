# 配置与权重

从项目根目录运行。Python 配置优先读取进程环境，然后读取 `.env.local`、`.env`。指定 `PHANMOVIE_ENV_FILE` 时只加载指定文件及进程环境。数据库连接、服务间令牌等进程级变量应直接注入进程。Docker 启动脚本用 `--env-file` 注入整个文件。

## 模型清单

默认根目录 `PHANMOVIE_MODEL_ROOT=/mnt/models/LTX-2.5`。下表给出默认的分文件布局。除 MSR LoRA 外，模型路径可相对于根目录，也可写成绝对路径。使用自己有权使用的兼容权重。

| 适用范围 | 配置变量 | 默认文件 |
|---|---|---|
| 所有工作流 | `PHANMOVIE_TEXT_ENCODER` | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` |
| 所有工作流 | `PHANMOVIE_VIDEO_VAE` | `vae/ltx-2.5-video-vae-bf16.safetensors` |
| 所有工作流 | `PHANMOVIE_AUDIO_VAE` | `vae/ltx-2.5-audio-vae-bf16.safetensors` |
| 时长预测 | `PHANMOVIE_DURATION_HEAD` | `model_patches/ltx-2.5-duration-head-bf16.safetensors` |
| 空间放大 | `PHANMOVIE_SPATIAL_UPSAMPLER` | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` |
| 两阶段 | `PHANMOVIE_TRANSFORMER` | `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` |
| 两阶段 | `PHANMOVIE_DISTILLED_LORA` | `loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors` |
| DFR | `PHANMOVIE_DFR_TRANSFORMER` | `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` |
| DFR | `PHANMOVIE_DFR_DETAILING_LORA` | `loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors` |
| DFR 时间放大 | `PHANMOVIE_TEMPORAL_UPSAMPLER` | `latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors` |
| 两种参考生成 | `PHANMOVIE_MSR_LORA` | `/mnt/models/LTX-2.5-Multiple-Subject-Reference/LTX-2.5-Licon-MSR-V2.safetensors` |

`PHANMOVIE_MSR_LORA` 单独指定绝对路径，需要含参考槽位信息的兼容权重。自定义风格由 `PHANMOVIE_STYLE_LORA_PATH` 和 `PHANMOVIE_STYLE_LORA_MAP` 指定，后者为从风格名称到路径的 JSON 对象。可写成 `loras/example.safetensors:0.8`，多个文件用逗号分隔。

```bash
python -m scripts.check_models --workflow dfr_msr
python -m scripts.check_models --workflow dfr_high_quality --temporal
```

## 服务配置

| 变量 | 用途 |
|---|---|
| `PHANMOVIE_DATABASE_URL` | 所有池共用的 PostgreSQL 连接。准备有建表权限的独立数据库。清理依赖会话锁，需直连数据库或使用会话级连接池 |
| `PHANMOVIE_INTERNAL_TOKEN` | Service 和 Executor 使用的共享随机令牌，须显式填写 |
| `PHANMOVIE_POOL` | 当前 Service 和 Executor 配对的工作流名称 |
| `PHANMOVIE_EXECUTION_MODE`、`PHANMOVIE_GPU_IDS` | 命名工作流池使用 `dual_gpu_shared_dev`，容器内设备编号示例为 `0,1` |
| `PHANMOVIE_EXECUTOR_BIND`、`PHANMOVIE_EXECUTOR_URL` | Executor 监听地址、调度器可达的 HTTP 地址。跨节点使用时需替换回环地址 |
| `PHANMOVIE_ROUTER_POOLS` | 工作流到 Service 地址列表的 JSON 映射，见 [Router 示例](phanmovie_router/example.env) |
| `PHANMOVIE_REFERENCE_WORKFLOW` | 参考请求默认使用 `dfr_msr`，也可选 `msr_two_stages`。Router 和 Service 保持一致 |
| `PHANMOVIE_PUBLIC_BASE_URL` | 外部可访问的下载地址前缀。为空时由请求推导 |
| `PHANMOVIE_PROXY_HOPS` | 信任的反向代理层数。直接提供服务时设为 0，使用代理时按实际拓扑设置 |
| `PHANMOVIE_OUTPUT_DIR` | 工作文件与视频目录，默认为 `outputs`。分布式部署应使用相同的绝对路径和共享读写存储 |
| `PHANMOVIE_RETENTION_HOURS` | 默认 24，从任务创建时起计时，处理中的任务受保护 |
| `PHANMOVIE_REAPER_INTERVAL_S` | 默认 300 秒，控制过期任务检查间隔。集群每小时检查孤立目录和上传文件，每天清理过期归档 |
| `PHANMOVIE_ARCHIVE_REQUESTS` | 默认 true。在输出目录的 `_request_archive` 下保存提示词、改写结果、由 Base64 解码得到的原图文件。归档保留当日及此前 30 个完整 UTC 日。设置 false 可停止新增归档，已有归档仍按期清理。共享数据库和输出目录的服务应使用相同设置 |

集群清理进程单独建立数据库连接，完成后关闭，不占用业务连接池名额。其他副本通过已有连接池检查清理时间。多个副本同时竞争执行权时，可能短暂建立额外连接。详见[数据库升级、清理和超时](charts/phanmovie/README.md#数据库升级与清理)。

## 可选提示词增强

设置 `PHANMOVIE_ENHANCER_BASE_URL` 和 `PHANMOVIE_ENHANCER_MODEL` 启用兼容 Chat Completions 的服务。API 密钥优先使用 `PHANMOVIE_ENHANCER_API_KEY`，为空会回退读取进程的 `OPENAI_API_KEY`。只填写可信端点。多个地址或模型以逗号分隔，同一组地址共用凭据。使用合成输入的测试命令为 `python -m scripts.smoke_enhancer --case text`。

可另设 `PHANMOVIE_ENHANCER_PRIMARY_BASE_URL` 和 `PHANMOVIE_ENHANCER_PRIMARY_MODEL` 指定匿名直连端点。配置 `PHANMOVIE_ENHANCER_EXTERNAL_FIRST=false` 可优先使用该端点。

服务默认加载[中文版提示词改写规则](_assets_/enhancement_guidance.md)。如需使用[英文版](_assets_/enhancement_guidance_en.md)，请将 `PHANMOVIE_ENHANCER_GUIDANCE` 设为英文文件的路径。使用随附的 Service 镜像时，路径为 `/srv/phanmovie-ha/_assets_/enhancement_guidance_en.md`。

## Docker 启动脚本

`PHANMOVIE_SHARED_DIR` 和 `PHANMOVIE_MODELS_DIR` 是宿主机上的绝对目录名，挂载后路径保持一致。前者覆盖容器内的 `PHANMOVIE_OUTPUT_DIR`。使用 `PHANMOVIE_DEVICES` 选择宿主机物理设备。`PHANMOVIE_ROUTER_IMAGE`、`PHANMOVIE_SERVICE_IMAGE`、`PHANMOVIE_GPU_IMAGE` 分别覆盖三个本地镜像标签。更多配置见 [Settings](app/config.py) 和 [Service 示例](deploy/example.env)。
