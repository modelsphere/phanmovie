# 用 Qwen4 改写视频提示词

Qwen4 作为独立的 SGLang 服务运行。Phanmovie 的 Service 通过兼容 Chat Completions 的接口调用它。默认安装 Phanmovie 时不会部署 Qwen4，也不会配置增强服务。已有兼容服务时，可直接使用下文的客户端配置。

示例约定命名空间为 `video`，增强服务的 Helm release 为 `qwen4`，视频服务为 `movie`。所有命令从仓库根目录执行。先确认当前 Kubernetes 上下文、可用资源和模型使用权限。

## 1. 准备模型和镜像

- [固定副本配置](sglang.yaml) 适配 [modelsphere/sglang 0.9.41](https://github.com/modelsphere/helm-charts/releases/tag/sglang-0.9.41)。示例申请同一节点的两张 GPU、128 GiB 内存和 16 GiB 临时存储，另设 16 GiB 共享内存。视频工作流的 GPU 另计。
- 将完整的 `Qwen4-35B-A3B` 权重和分词器放在可调度节点的 `/data/models/Qwen4-35B-A3B` 下，或覆盖 `model.localPath` 并指定匹配的 `nodeSelector`。逐项核对 `model.safetensors.index.json` 引用的文件。启动前的 glob 检查只检查文件类型是否存在。
- `registry.example.org/sglang:qwen4` 是占位符。准备支持 Qwen4 多模态输入、解析器及示例启动参数的 SGLang 镜像，将仓库名和已验证的标签分别写入环境变量 `QWEN_IMAGE_REPOSITORY` 和 `QWEN_IMAGE_TAG`。可在标签后附加镜像摘要。使用 A100 时需确认构建支持 SM80 的 QSA 解码。示例不在容器启动时改写 SGLang 源码，也不默认启用模型仓库的远程代码。
- 此示例使用集群内的匿名 ClusterIP。按需用网络策略限制访问。只有在信任该服务时才接入请求文本和图片。

## 2. 先用固定副本验证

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

保留端口转发，在另一终端使用已安装 Phanmovie 依赖的 Python 环境执行以下命令。

```bash
python scripts/smoke_qwen4.py --base-url http://127.0.0.1:8050 --model Qwen4-35B-A3B
```

[验证脚本](../../scripts/smoke_qwen4.py) 检查模型列表、中文算术、合成图片中的蓝色圆形和 SGLang 的运行与等待请求指标。成功时会输出包含 `"metrics": "ok"` 的 JSON。它不读取用户素材，也不需要视频任务。

## 3. 接入 Phanmovie

在[视频服务的配置](../../charts/phanmovie/README.md)后叠加 [client.yaml](client.yaml)。先检查渲染结果，再按现有发布流程升级。保留原有镜像、存储和其余覆盖文件。

```bash
helm template movie charts/phanmovie -n video -f video.local.yaml -f deploy/qwen4/client.yaml
```

该文件把 `http://qwen4:8050/v1` 和模型名传给各池的 Service，Executor 不接收这些变量。默认优先使用 Qwen4。若已配置其他增强端点，设置 `PHANMOVIE_ENHANCER_EXTERNAL_FIRST` 为字符串 `"true"` 可让 Qwen4 作为后备。所有增强器均失败时，服务沿用原提示词。

Qwen4 直连请求和外部增强请求的读取超时均为 60 秒，分别由 `PHANMOVIE_ENHANCER_PRIMARY_TIMEOUT_S` 和 `PHANMOVIE_ENHANCER_TIMEOUT_S` 控制。切换到后备端点时，读取超时单独计算。使用需鉴权的端点时参照[配置说明](../../env.md)，将密钥放入 Secret，并通过 `valueFrom.secretKeyRef` 引用。

## 4. 可选的 Qwen4 扩缩容

这部分控制增强服务，和[视频池扩缩容](../../charts/phanmovie/README.md#视频池自动扩缩容)独立。先安装 Prometheus Operator、LLMScaler 控制器、JobSLORequirement CRD 和决策服务。检查 ServiceMonitor 的选择标签，确认 Prometheus 能采集每个 Pod 的 `sglang:num_queue_reqs` 和 `sglang:num_running_reqs`。可以先只在固定副本配置上加 `--set serviceMonitor.enabled=true` 完成采集验证。

[scaling.yaml](scaling.yaml) 启用 ServiceMonitor 和 LLMScaler。[jobslo.yaml](jobslo.yaml) 按 Pod 去除张量并行 rank 的重复计数，再累加等待和运行中的请求。示例每副本目标深度为 2，范围为 1–2 个副本。使用其他 release 或命名空间时，一起修改服务地址、`serviceId`、策略名称、命名空间及查询中的 `app` 和 `namespace`。两个文件中的副本上下限应保持一致。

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

此处 `DECISION_URL` 为决策服务基址。策略单独由 kubectl 管理。回退时先按第 2 步恢复固定副本并确认服务就绪，再移除对应的 JobSLORequirement。单独卸载 SGLang release 会留下该策略。
