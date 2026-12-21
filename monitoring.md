# Task monitoring

Scrape the Server's `/metrics` endpoint. Use **terminal outcomes** to measure reliability, and **enhancer attempts** to diagnose providers. A task can have multiple attempts and only one committed outcome.

| Monitoring outcome | Meaning | V3 task status | Counts toward the error rate denominator |
| --- | --- | --- | --- |
| `succeeded` | Generation succeeded | `succeeded` | Yes |
| `warning` | Enhancer explicitly rejected the rewrite with `[NSFW]` | `failed` | No |
| `failed` | Any other terminal failure, including invalid input | `failed` | Yes |

A refusal stops processing before GPU submission. V3 retains its existing public error code and message. The generic public rewrite error alone cannot identify NSFW. HTTP requests rejected before task creation, health probes and transient queue errors do not create task outcomes.

## Metrics

| Metric | Labels | Counts |
| --- | --- | --- |
| `phanmovie_jobs_finished_total` | `status` | Terminal outcomes across the shared database |
| `phanmovie_pool_jobs_finished_total` | `pool,status` | Terminal outcomes per workflow |
| `phanmovie_pool_completed_24h` | `pool,status` | Gauge by finish time, independent of job cleanup |
| `phanmovie_retained_failures` | none | Gauge of retained errors, excluding known refusals |
| `phanmovie_nsfw_rejections_total` | `pool,model,code` | Terminal warnings with `code="W1001"` |
| `phanmovie_task_errors_total` | `pool,stage,model,code` | One error per failed task, attributed to the final cause |
| `phanmovie_prompt_enhancer_attempts_total` | `pool,model,result` | Endpoint attempts by `succeeded`, `warning` or `failed` |
| `phanmovie_enhancer_attempt_errors_total` | `pool,model,code` | Failed endpoint attempts, including recovered errors |
| `phanmovie_enhancer_fallback_total` | `pool,from_model,to_model,result` | Model switches by the destination model's final result |

`model` is the configured model name, `unknown` for missing model attribution, or `none` outside enhancement. Labels exclude task IDs, prompts, endpoints and exception text. Each address tried for the same model counts as an attempt. Switching addresses within a model does not increment the fallback counter. The existing `phanmovie_prompt_rewrites_total` describes committed rewrite audits, independently of model switching.

| Example | Terminal counter | Attempt errors | Fallback result |
| --- | --- | --- | --- |
| Model A times out writing, Model B succeeds, GPU succeeds | `succeeded` | Model A E2002 | `succeeded` |
| Model A times out writing, Model B rejects | `warning` W1001 from Model B | Model A E2002 | `warning` |
| Model A times out writing, Model B returns HTTP 413 | `failed` E2004 from Model B | Model A E2002 and Model B E2004 | `failed` |

## Code reference

| Code | Stage | Meaning |
| --- | --- | --- |
| W1001 | NSFW warning | Explicit refusal in the streamed or decoded rewrite |
| E1001 | input | Pillow reported `Truncated File Read` while reading an input image |
| E1002 | input | Empty, corrupt or unrecognized image |
| E1003 | input | Staged image exceeds 8 MiB before Base64 encoding for the enhancer |
| E1004 | input | MSR has no subject reference |
| E1005 | input | Invalid MSR image, background or audio slot layout |
| E1006 | input | Inline asset Base64 decoding failed |
| E1099 | input | Other invalid input |
| E2001 | enhancer | Connection timeout |
| E2002 | enhancer | Request write timeout |
| E2003 | enhancer | Response read timeout |
| E2004 | enhancer | HTTP 413 |
| E2005 | enhancer | HTTP 429 |
| E2006 | enhancer | HTTP 5xx |
| E2007 | enhancer | Empty output |
| E2008 | enhancer | Output failed validation with `finish_reason=length` |
| E2009 | enhancer | Invalid JSON, response structure or MSR model output |
| E2010 | enhancer | Interrupted or incomplete SSE stream |
| E2011 | enhancer | Connection or transport failure |
| E2012 | enhancer | Other HTTP 4xx |
| E2099 | enhancer | Other enhancer failure, including missing configuration |
| E3001 | database | Database pool acquisition timeout |
| E3002 | database | Database connection failure |
| E3003 | database | Database statement or lock timeout |
| E3004 | executor | Submission retries exhausted without a more specific cause |
| E3005 | executor | Execution receipt unavailable after recovery attempts |
| E4001 | gpu | GPU out of memory |
| E4002 | gpu | Inference timeout |
| E4003 | gpu | Other GPU execution failure |
| E4004 | gpu | Video validation failed or timed out |
| E5001 | storage | File I/O failure |
| E9999 | unknown | No supported classification available |

E1001 identifies the read failure. It cannot establish where the bytes were lost. E2008 only applies to rejected output. A valid rewrite ending with `length` still succeeds. An executor admission failure enters the terminal counters only when the task exhausts retries. A later successful submission contributes no terminal error.

## PromQL

Replace `example-namespace` with the namespace of your deployment. These examples assume a single database. Each API replica exposes the same shared counters. Take `max` across replicas **before** computing `increase`, and retain the database or cluster label when selecting more than one installation. The examples use a one-hour range and 30-second resolution. Prometheus extrapolates increases between scrapes. Use the 24-hour gauge for the exact rolling day. Show an absent ratio as N/A when the denominator is zero.

### Terminal errors by workflow and code

Use `{{pool}} {{code}}` as the legend. Add `stage, model` to the outer grouping to show the source.

```promql
sum by (pool, code) (
  increase((max by (pool, stage, model, code) (
    phanmovie_task_errors_total{namespace="example-namespace"}
  ))[1h:30s])
) > 0
```

### NSFW warnings by model

```promql
increase((max by (pool, model, code) (
  phanmovie_nsfw_rejections_total{namespace="example-namespace",code="W1001"}
))[1h:30s])
```

### Success and error percentages excluding warnings

The two results per pool have labels `status="succeeded"` and `status="failed"`. Both use the sum of successes and errors as the denominator.

```promql
100 * increase((max by (pool, status) (
  phanmovie_pool_jobs_finished_total{namespace="example-namespace",status=~"succeeded|failed"}
))[1h:30s])
/ on (pool) group_left()
(sum by (pool) (increase((max by (pool, status) (
  phanmovie_pool_jobs_finished_total{namespace="example-namespace",status=~"succeeded|failed"}
))[1h:30s])) > 0)
```

### NSFW percentage of all terminal tasks

```promql
100 * increase((max by (pool) (
  phanmovie_pool_jobs_finished_total{namespace="example-namespace",status="warning"}
))[1h:30s])
/ (sum by (pool) (increase((max by (pool, status) (
  phanmovie_pool_jobs_finished_total{namespace="example-namespace"}
))[1h:30s])) > 0)
```

### Enhancer attempt errors by code

```promql
increase((max by (pool, model, code) (
  phanmovie_enhancer_attempt_errors_total{namespace="example-namespace"}
))[1h:30s]) > 0
```

### Timeout percentage of non-warning attempts by model

```promql
100 * sum by (pool, model) (increase((max by (pool, model, code) (
  phanmovie_enhancer_attempt_errors_total{namespace="example-namespace",code=~"E200[123]"}
))[1h:30s]))
/ (sum by (pool, model) (increase((max by (pool, model, result) (
  phanmovie_prompt_enhancer_attempts_total{namespace="example-namespace",result=~"succeeded|failed"}
))[1h:30s])) > 0)
```

### Model switches and recovery percentage

The first query shows all outcomes. The second gives successful rewrites as a percentage of switches with a non-warning result. GPU execution may still fail later.

```promql
increase((max by (pool, from_model, to_model, result) (
  phanmovie_enhancer_fallback_total{namespace="example-namespace"}
))[1h:30s])
```

```promql
100 * increase((max by (pool, from_model, to_model) (
  phanmovie_enhancer_fallback_total{namespace="example-namespace",result="succeeded"}
))[1h:30s])
/ (sum by (pool, from_model, to_model) (increase((max by (pool, from_model, to_model, result) (
  phanmovie_enhancer_fallback_total{namespace="example-namespace",result=~"succeeded|failed"}
))[1h:30s])) > 0)
```

### Rolling 24-hour task counts

```promql
max by (pool, status) (phanmovie_pool_completed_24h{namespace="example-namespace"})
```

## Rollout and persistence

Deploy the updated Server and Executor for full classification. The existing queue migration adds counter tables, a completion code column and a trigger. The trigger commits the issue with the lease-checked terminal update. Rollback, a lost lease, another update to an already completed task, and imported historical tasks do not increment cumulative issue counters. Cleanup leaves cumulative counters intact. Attempt recording is best effort and independent of job completion, so an unavailable database can leave gaps in attempt data.

The existing lifecycle totals retain their historical baseline. Previously unclassified failures stay in `failed`. The new counters have no historical backfill. Older writers can still produce unclassified failures (`E9999`) during rollout. Use a window fully after the rollout when comparing error counts by code to the failed total. Update panels that compute errors as all outcomes minus successes to select `status="failed"` explicitly.
