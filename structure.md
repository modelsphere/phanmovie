# From request to download

```mermaid
flowchart LR
  C[Client] --> R[Router]
  R --> S[Workflow pool Server]
  S <--> P[(PostgreSQL)]
  S --> E[Paired Executor]
  E --> G[GPU inference worker]
  S <--> V[(Shared writable volume)]
  G --> V
  M[(Read-only model volume)] --> G
  S --> H[Prompt enhancement service]
```

1. The Router selects a pool based on the workflow and input media. Each pool accepts generation tasks for its own workflow. All pools share task records and output files for status queries and downloads.
2. The Server validates the request, records the task and returns its ID. A preprocessing worker stages the media. By default, it requires a valid [prompt rewrite](env.md#prompt-enhancement) before the task reaches the GPU queue.
3. The scheduler leases a ready task and calls its paired Executor. The Executor starts a GPU worker to run the selected inference pipeline.
4. The client polls for the MP4 URL and downloads the video from the Server. A maintenance worker removes expired tasks and files.

## Components

| Directory | Responsibilities |
| --- | --- |
| [app](app/) | Configuration, task lifecycle, database access, workflows and the standalone entry point |
| [phanmovie_router](phanmovie_router/) | HTTP forwarding, workflow selection and shared protocol |
| [phanmovie_service](phanmovie_service/) | V3 API, media preprocessing, prompt enhancement, scheduling and access logs |
| [phanmovie_executor](phanmovie_executor/) | Task execution, worker processes, model modules and inference pipelines |

## Storage and access

All replicas in a deployment must share one database and mount the same output directory at the same path. Helm defaults to CloudNativePG. It can also start a single PostgreSQL instance or connect to an existing database. The single-host Docker configuration runs PostgreSQL in Compose.

Task directories can contain prompt text, staged media and execution parameters. Restrict access to both the database and the output directory. Access logs can include client addresses, paths and query strings. Keep credentials out of URLs.

`PHANMOVIE_ARCHIVE_REQUESTS` is enabled by default. The service stores inputs and prompt rewrites under `_request_archive` by date and task ID. Archives expire separately from tasks. Keep the archive outside public download paths. See [service settings](env.md#service-settings).
