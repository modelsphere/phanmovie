# Prompt enhancement with Qwen4

Qwen4 runs as a separate SGLang service. The Phanmovie Server calls its Chat Completions compatible API. A default Phanmovie installation leaves prompt enhancement unconfigured. If you already have a compatible service, skip to [connecting Phanmovie](#3-connect-phanmovie).

These examples use namespace `video`, SGLang release `qwen4` and Phanmovie release `movie`. Run commands from the repository root. Check the Kubernetes context, available resources and model permissions before deploying.

## 1. Prepare the model and image

- The [fixed replica configuration](sglang.yaml) targets [modelsphere/sglang 0.9.41](https://github.com/modelsphere/helm-charts/releases/tag/sglang-0.9.41). It requests two GPUs on one node, 128 GiB of RAM, 16 GiB of ephemeral storage and 16 GiB of shared memory. Video workflow pools need their own GPUs.
- Place the full `Qwen4-35B-A3B` weights and tokenizer under `/data/models/Qwen4-35B-A3B` on eligible nodes. Alternatively, override `model.localPath` and set a matching `nodeSelector`. Verify every file listed in `model.safetensors.index.json`. The startup glob checks only confirm that matching file types exist.
- Replace the placeholder `registry.example.org/sglang:qwen4` with a tested SGLang build that supports Qwen4 multimodal inputs, the parser and the example launch arguments. Set `QWEN_IMAGE_REPOSITORY` and `QWEN_IMAGE_TAG` separately. You may append a digest to the tag. For A100 GPUs, verify SM80 support for QSA decoding. The example leaves the SGLang source unchanged at startup and disables remote model code by default.
- The example uses an unauthenticated ClusterIP service. Limit access with network policies as appropriate. Only send prompts and images to a service you trust.

## 2. Verify a fixed replica count

```bash
helm repo add modelsphere https://modelsphere.github.io/helm-charts
helm repo update modelsphere
chart_dir=$(mktemp -d)
helm pull modelsphere/sglang --version 0.9.41 --destination "$chart_dir"
chart="$chart_dir/sglang-0.9.41.tgz"

helm template qwen4 "$chart" -n video -f deploy/qwen4/sglang.yaml \
  --set-string image.repository="${QWEN_IMAGE_REPOSITORY:?}" \
  --set-string image.tag="${QWEN_IMAGE_TAG:?}"

helm upgrade --install qwen4 "$chart" -n video --create-namespace \
  -f deploy/qwen4/sglang.yaml \
  --set-string image.repository="${QWEN_IMAGE_REPOSITORY:?}" \
  --set-string image.tag="${QWEN_IMAGE_TAG:?}" --wait --timeout 45m
kubectl -n video port-forward service/qwen4 8050:8050
```

Keep port forwarding active. In a second terminal with the Phanmovie Python dependencies installed, run the smoke test. If the endpoint requires authentication, supply its key through the `PHANMOVIE_ENHANCER_PRIMARY_API_KEY` environment variable. The script reads it directly from the environment.

```bash
python scripts/smoke_qwen4.py --base-url http://127.0.0.1:8050 --model Qwen4-35B-A3B
```

The [test script](../../scripts/smoke_qwen4.py) checks the model list, an arithmetic question in Chinese, recognition of a blue circle in a synthetic image, and the SGLang running and queued request metrics. A successful run prints JSON containing `"metrics": "ok"`. It uses no user media or video tasks.

## 3. Connect Phanmovie

Apply [client.yaml](client.yaml) after your [Phanmovie values](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie). Keep the existing image, storage, database and other overrides. The example uses the local chart in a sibling checkout. After publication, you can set `VIDEO_CHART=modelsphere/phanmovie`.

```bash
helm template movie "${VIDEO_CHART:-../helm-charts/charts/phanmovie}" -n video -f video.local.yaml -f deploy/qwen4/client.yaml
```

Use this offline render only to inspect configuration. With the default CloudNativePG settings, Helm cannot read the password offline and omits the database Secret. For deployment, add `-f deploy/qwen4/client.yaml` to your usual cluster-connected `helm upgrade --install` command.

The overlay passes `http://qwen4:8050/v1` and the model name only to the Server in each pool. By default, the Server tries Qwen4 first. To try other configured endpoints first and keep Qwen4 as a fallback, set `PHANMOVIE_ENHANCER_EXTERNAL_FIRST` to the string `"true"`. A response containing `[NSFW]` stops all further attempts. If no model returns a valid rewrite, the task fails before GPU execution.

Direct Qwen4 calls use `PHANMOVIE_ENHANCER_PRIMARY_TIMEOUT_S` for reads (default 60 seconds). Connecting and writing each use the smaller of 10 seconds and that read timeout. External calls such as Kimi use separate [connect, write and read settings](../../env.md#prompt-enhancement), defaulting to 10, 60 and 60 seconds respectively. Each fallback request starts with its own timeouts.

For an authenticated Qwen4 endpoint, add the following to your Phanmovie values. Create the referenced Secret key in the Phanmovie namespace before upgrading. Store the raw token without the `Bearer` prefix. The Server uses `PHANMOVIE_ENHANCER_API_KEY` only for the external endpoint. See [prompt enhancement settings](../../env.md#prompt-enhancement).

```yaml
server:
  enhancerEnv:
    PHANMOVIE_ENHANCER_PRIMARY_API_KEY:
      valueFrom:
        secretKeyRef:
          name: phanmovie-enhancer
          key: PHANMOVIE_ENHANCER_PRIMARY_API_KEY
```

## 4. Optional Qwen4 autoscaling

Qwen4 scales independently of the [video pools](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#autoscaling). Install Prometheus Operator, the LLMScaler controller, the JobSLORequirement CRD and the decision service. Check ServiceMonitor selector labels and verify that Prometheus collects `sglang:num_queue_reqs` and `sglang:num_running_reqs` for each Pod. To check collection first, add `--set serviceMonitor.enabled=true` to the fixed replica configuration.

[scaling.yaml](scaling.yaml) enables ServiceMonitor and LLMScaler. [jobslo.yaml](jobslo.yaml) removes duplicate tensor-parallel rank counts per Pod before summing queued and running requests. The example targets two requests per replica and allows one to two replicas. If you change the namespace or release, update the service address, `serviceId`, policy name, namespace and the `app` and `namespace` query labels. Keep the replica limits in both files consistent.

```bash
kubectl diff -f deploy/qwen4/jobslo.yaml
kubectl apply -f deploy/qwen4/jobslo.yaml
helm upgrade qwen4 "$chart" -n video -f deploy/qwen4/sglang.yaml \
  -f deploy/qwen4/scaling.yaml \
  --set-string image.repository="${QWEN_IMAGE_REPOSITORY:?}" \
  --set-string image.tag="${QWEN_IMAGE_TAG:?}" \
  --set-string scaler.serverAddress="${DECISION_URL:?}" --wait --timeout 45m
kubectl -n video get deployment,llmscaler,jobslorequirement
```

Set `DECISION_URL` to the decision service base URL. The JobSLORequirement is managed separately with kubectl and survives an SGLang uninstall. To roll back, restore the fixed replica configuration from step 2, wait for readiness and then remove the JobSLORequirement.
