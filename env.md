# Configuration and model weights

Run commands from the project root. The Python configuration loader reads process environment variables first, then `.env.local` and `.env`. Set `PHANMOVIE_ENV_FILE` to load only the specified file and process environment. Inject process-level variables such as the database URL and internal token directly into the process. The Docker scripts use `--env-file`.

## Model files

The application and Helm chart default to `PHANMOVIE_MODEL_ROOT=/mnt/models/LTX-2.5`. The single-host script `deploy/standalone.sh` uses `PHANMOVIE_MODELS_DIR` itself as the default root. In Helm, set `models.root: "."` to use the mount directory directly.

The table lists the default split weights. With the exception of the MSR LoRA, paths can be absolute or relative to the model root. Use compatible weights that you have permission to use.

| Used by | Environment variable | Default file |
| --- | --- | --- |
| All workflows | `PHANMOVIE_TEXT_ENCODER` | `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` |
| All workflows | `PHANMOVIE_VIDEO_VAE` | `vae/ltx-2.5-video-vae-bf16.safetensors` |
| All workflows | `PHANMOVIE_AUDIO_VAE` | `vae/ltx-2.5-audio-vae-bf16.safetensors` |
| Duration prediction | `PHANMOVIE_DURATION_HEAD` | `model_patches/ltx-2.5-duration-head-bf16.safetensors` |
| Spatial upscaling | `PHANMOVIE_SPATIAL_UPSAMPLER` | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` |
| Two-stage workflows | `PHANMOVIE_TRANSFORMER` | `diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` |
| Two-stage workflows | `PHANMOVIE_DISTILLED_LORA` | `loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors` |
| DFR | `PHANMOVIE_DFR_TRANSFORMER` | `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` |
| DFR | `PHANMOVIE_DFR_DETAILING_LORA` | `loras/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors` |
| DFR temporal upscaling | `PHANMOVIE_TEMPORAL_UPSAMPLER` | `latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors` |
| Both reference workflows | `PHANMOVIE_MSR_LORA` | `/mnt/models/LTX-2.5-Multiple-Subject-Reference/LTX-2.5-Licon-MSR-V2.safetensors` |

Set `PHANMOVIE_MSR_LORA` to an absolute path to compatible weights with reference slot metadata. For custom styles, set `PHANMOVIE_STYLE_LORA_PATH` or use `PHANMOVIE_STYLE_LORA_MAP`, a JSON object mapping style names to paths. Append a strength as in `loras/example.safetensors:0.8` and separate multiple files with commas.

```bash
python -m scripts.check_models --workflow dfr_msr
python -m scripts.check_models --workflow dfr_high_quality --temporal
```

## Service settings

For **Helm**, [database settings](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#database) support `database.standalone.enabled: true` for a new PostgreSQL instance. With standalone mode disabled and `database.create: true`, Helm selects a direct `database.url`, then `database.existingSecret` with `database.existingSecretKey` (default `url`), then `database.fromSecret` (CloudNativePG by default). Prefer an existing Secret for external PostgreSQL credentials. Helm injects the connection URL and generates a shared token that it reuses on upgrades. Set `runtime.existingSecret` to manage the token yourself. Keep the same database on upgrade to preserve tasks.

For **Docker Compose**, the single-host script generates both credentials. For **manual Docker deployments**, supply the URL and token in `cluster.env`.

| Variable | Purpose |
| --- | --- |
| `PHANMOVIE_DATABASE_URL` | Connection URL for the dedicated PostgreSQL database shared by all pools in one deployment. The role needs table creation privileges. Cleanup and registration of existing uploads use session locks and require a direct connection or session pooling. |
| `PHANMOVIE_DB_POOL_MAX_SIZE` | Per-process connection limit. Accepts a positive integer or a JSON map of role limits. Defaults are `{"executor":1,"schedule":2,"prepare":2,"api":4}`. |
| `PHANMOVIE_DB_POOL_MAX_IDLE_SECONDS` | Idle time before the pool can release excess connections. Defaults to 15 seconds. Each Executor keeps one connection between GPU jobs. Other roles can shrink to zero. |
| `PHANMOVIE_INTERNAL_TOKEN` | Shared random token for communication between the Server and Executor. |
| `PHANMOVIE_POOL` | Workflow served by this Server and Executor pair. |
| `PHANMOVIE_EXECUTION_MODE`, `PHANMOVIE_GPU_IDS` | Named workflow pools use `dual_gpu_shared_dev` with container GPU IDs `0,1`. |
| `PHANMOVIE_EXECUTOR_BIND`, `PHANMOVIE_EXECUTOR_URL` | Executor listening address and the URL used by the scheduler. Use reachable addresses for cross-node traffic. |
| `PHANMOVIE_ROUTER_POOLS` | JSON mapping of workflow names to Server URL lists. See the [Router example](phanmovie_router/example.env). |
| `PHANMOVIE_REFERENCE_WORKFLOW` | Default reference workflow, either `dfr_msr` (default) or `msr_two_stages`. Keep the Router and Server in sync. |
| `PHANMOVIE_PUBLIC_BASE_URL` | Public download URL prefix. If empty, the Server derives it from the request. |
| `PHANMOVIE_PROXY_HOPS` | Number of trusted reverse proxy hops. Set to 0 for direct access, or match your proxy chain. |
| `PHANMOVIE_OUTPUT_DIR` | Working files and generated videos. Defaults to `outputs`. Replicas need the same absolute path on shared writable storage. |
| `PHANMOVIE_RETENTION_HOURS` | Task lifetime from creation, 24 hours by default. Active tasks are protected. |
| `PHANMOVIE_REAPER_INTERVAL_S` | Cleanup interval in seconds. Defaults to 300. The cluster checks orphaned directories and uploads hourly and expires archives daily. |
| `PHANMOVIE_ARCHIVE_REQUESTS` | Defaults to `true`. Saves prompts, rewrites and decoded images under `_request_archive` by date. Retains the current UTC day and the previous 30 days. Set to `false` to stop new archives. Existing archives still expire. Use the same setting across replicas. |

When accepting a job, the Executor waits up to 4 seconds for a database connection. If acquisition times out, the Executor returns HTTP 503 before starting GPU work. The scheduler retries within the job's submission limit.

The cleanup worker opens a separate database connection for the duration of its work. Other replicas use their connection pools to check when cleanup is due. Concurrent attempts to become the cleanup worker may briefly open extra connections. See [schema upgrades and cleanup](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#schema-upgrades-and-cleanup).

## Prompt enhancement

Configure at least one trusted enhancer for each Server pool. By default, every V3 task needs a successful rewrite before GPU execution, even when the client sends `preprocess_prompt=false`. A Server can pass its readiness check without an enhancer, so verify the configuration with a test request. A refusal stops retries. If all configured models fail, the task fails without submitting the original prompt.

**For isolated tests only**, set `PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT=true` on the Service and restart all preparation workers in the test pool. With Compose, run `PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT=true ./deploy/standalone.sh up`. The worker applies its current setting to every job it prepares, including queued requests. Unset the variable or set it to `false` (the default) and restart to restore mandatory rewriting.

The test setting skips all enhancer calls, including refusal checks and automatic background detection. The Service still validates media and normalizes the prompt. MSR keeps the first four subject images in input order and preserves an explicit background.

Only the Service controls prompt enhancement. The [Executor](phanmovie_executor/README.md) encodes the supplied text directly and ignores the legacy `enhance_prompt` option.

Set `PHANMOVIE_ENHANCER_BASE_URL` and `PHANMOVIE_ENHANCER_MODEL` for a Chat Completions compatible service. The client uses `PHANMOVIE_ENHANCER_API_KEY` and falls back to `OPENAI_API_KEY` from the process environment. Configure only trusted endpoints. Separate multiple addresses or models with commas. Endpoints in the same group share credentials. Test with synthetic input using `python -m scripts.smoke_enhancer --case text`.

External endpoints such as Kimi use the following timeouts. Each value accepts positive, finite seconds, including fractions.

| Variable | Default | Applies to |
| --- | ---: | --- |
| `PHANMOVIE_ENHANCER_CONNECT_TIMEOUT_S` | 10 | Opening the connection, including proxy setup and TLS. |
| `PHANMOVIE_ENHANCER_WRITE_TIMEOUT_S` | 60 | Sending request headers and body, including inline images. |
| `PHANMOVIE_ENHANCER_TIMEOUT_S` | 60 | Waiting for response data, including reads from a streaming response. |

These limits apply to individual socket operations. The whole request can take longer. Each fallback attempt uses the timeouts for its endpoint.

For a direct endpoint such as Qwen4, set `PHANMOVIE_ENHANCER_PRIMARY_BASE_URL` and `PHANMOVIE_ENHANCER_PRIMARY_MODEL`. Supply its own bearer token in `PHANMOVIE_ENHANCER_PRIMARY_API_KEY` if required. Leaving it empty sends no Authorization header to this endpoint. The direct client never inherits the external key or `OPENAI_API_KEY`. Set `PHANMOVIE_ENHANCER_EXTERNAL_FIRST=false` to try the direct endpoint first.

Direct endpoints use `PHANMOVIE_ENHANCER_PRIMARY_TIMEOUT_S` for reads (default 60 seconds). Connect and write timeouts each equal the smaller of 10 seconds and the direct read timeout, regardless of request order.

The Server loads the [Chinese prompt rewriting rules](_assets_/enhancement_guidance.md) by default. To use the [English rules](_assets_/enhancement_guidance_en.md), set `PHANMOVIE_ENHANCER_GUIDANCE` to the English file path. The Server image includes it at `/srv/phanmovie-ha/_assets_/enhancement_guidance_en.md`.

## Docker startup scripts

Set `PHANMOVIE_SHARED_DIR` and `PHANMOVIE_MODELS_DIR` to absolute host paths. The containers mount them at the same paths. The shared directory overrides `PHANMOVIE_OUTPUT_DIR`. Use `PHANMOVIE_DEVICES` to select physical GPUs. Override individual local images with `PHANMOVIE_ROUTER_IMAGE`, `PHANMOVIE_SERVICE_IMAGE` and `PHANMOVIE_GPU_IMAGE`. See [Settings](app/config.py) and the [Server example](deploy/example.env).
