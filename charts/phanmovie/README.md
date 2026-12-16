# Phanmovie Helm Chart

该 Chart 部署一个 Router，并为每个启用的工作流创建一个 Service 和一个 Deployment。每个工作流 Pod 包含配对的 Service 和 Executor，申请两张 GPU。默认四个工作流各一个副本，共申请八张 GPU。以下示例只启用两阶段文生视频池。

## 准备资源

- 将三类本地构建的镜像加载到节点，或通过 `images.router`、`images.server`、`images.executor` 指定集群可拉取的镜像。
- 在目标命名空间创建运行时 Secret。默认名称为 `<release>-runtime`，包含 `PHANMOVIE_DATABASE_URL` 和 `PHANMOVIE_INTERNAL_TOKEN`。也可用 `runtime.existingSecret` 指向已有 Secret。使用专用 PostgreSQL 数据库。
- 所有副本需要共享可读写的输出目录。可指定 `sharedStorage.existingClaim`，留空时 Chart 会申请 ReadWriteMany PVC。
- 通过 `models.existingClaim` 提供只读模型卷，或将模型树放置在 GPU 节点的 `models.hostPath` 下。默认宿主机路径为 `/data/models`。模型根目录和 MSR LoRA 路径相对于挂载点填写。

## 单池示例

在仓库根目录保存为 `video.local.yaml`，将卷名和镜像标签替换为本集群实际资源。

```yaml
images:
  router: phanmovie-router:local
  server: phanmovie-service:local
  executor: phanmovie-executor:local
runtime:
  existingSecret: movie-runtime
sharedStorage:
  existingClaim: video-output
models:
  existingClaim: video-models
pools:
  ti2vid_two_stages: {enabled: true, replicaCount: 1}
  msr_two_stages: {enabled: false}
  dfr_high_quality: {enabled: false}
  dfr_msr: {enabled: false}
```

先在本地渲染并检查资源、镜像、Secret 引用和工作流路由。

```bash
helm lint charts/phanmovie -f video.local.yaml
helm template movie charts/phanmovie -n video -f video.local.yaml
```

确认集群上下文和命名空间后，可运行 `helm upgrade --install movie charts/phanmovie -n video -f video.local.yaml`。Router 默认是集群内部的 ClusterIP 服务，端口 8080。可通过 `kubectl -n video port-forward service/movie-router 8080:8080` 从本地访问。

## 可选配置

- `pools.<workflow>.enabled=false` 会移除该池及路由。`replicaCount=0` 保留路由，但该池没有就绪副本。
- `server.config.publicBaseUrl` 控制下载地址。通过代理对外提供服务时请配置可信入口和访问控制。
- `server.enhancerEnv` 用于只注入 Service 的增强器变量。密钥使用 `valueFrom.secretKeyRef`。共用的 `runtime.extraEnv` 也会传给 Executor。
- `serviceMonitor.enabled` 默认为 false，启用前应安装相应的监控 CRD。所有可调项见 [values.yaml](values.yaml)。

## 视频池自动扩缩容

默认按 `replicaCount` 运行。为单个工作流开启 `pools.<workflow>.autoscaling.enabled` 后，由 LLMScaler 调整这个池的 Deployment。Router、未开启扩缩容的池和 Qwen4 仍按各自配置运行。每增加一个视频池副本需要两张 GPU。

两种模式都需要 [LLMScaler 控制器](https://github.com/modelsphere/helm-charts/tree/main/charts/llmscaleoperator)、Prometheus Operator 的 ServiceMonitor CRD、Prometheus 和 kube-state-metrics。将 `serviceMonitor.labels` 改成 Prometheus 选择的标签。各池的 `/metrics` 会报告整池的等待任务数和执行任务数。查询用命名空间、Service 和工作流名限定范围，再用 `max` 去除多个副本的重复计数。

| `autoscaling.provider` | 需填写的基址 | 生成的扩缩容资源 |
|---|---|---|
| `Prometheus`，默认 | `autoscaling.prometheusURL` | LLMScaler 按每个就绪副本的等待任务数扩缩，`readyJobsPerReplica` 默认 1。有执行中的任务时，另一项指标用于抑制缩容 |
| `JobSLO` | `autoscaling.decisionURL` | LLMScaler 和 JobSLORequirement。需要安装相应 CRD 和[决策服务](https://github.com/modelsphere/helm-charts/tree/main/charts/llm-slo-decision-gen)，由决策服务根据队列深度计算目标副本数 |

[示例文件](../../deploy/autoscaling.yaml) 只对 `ti2vid_two_stages` 开启扩缩容，范围为 1–3 个副本。以下命令在前面的单池示例上分别渲染两种模式。把环境变量设为控制器能访问的服务基址，检查输出后再选用其中一种。

```bash
helm template movie charts/phanmovie -n video -f video.local.yaml -f deploy/autoscaling.yaml \
  --set-string autoscaling.decisionURL="${DECISION_URL:?}"

helm template movie charts/phanmovie -n video -f video.local.yaml -f deploy/autoscaling.yaml \
  --set autoscaling.provider=Prometheus \
  --set-string autoscaling.prometheusURL="${PROMETHEUS_URL:?}"
```

- `minReplicas` 和 `maxReplicas` 默认分别为 1 和 2。至少保留一个副本上报队列。缩容稳定窗口 `scaleDownStabilizationSeconds` 默认 300 秒。
- JobSLO 模式下，`maxDepth` 表示每个副本的目标任务数，默认 1。`jobSLO.minReplicas` 和 `jobSLO.maxReplicas` 可进一步收窄范围。默认开启 `jobSLO.holdWhileExecuting`，任务正在执行且队列未超出容量时保留现有容量。若任务指标丢失，使用期望副本数估算容量，副本指标也缺失则按策略上限估算。关闭保护后直接使用等待数与执行数之和。
- 在线 Helm 升级会用 `lookup` 读取当前副本数，避免启用扩缩容时重置运行中的池。离线渲染不会为自动扩缩容的 Deployment 写入 `spec.replicas`。从固定副本切换时，先确认控制器在运行且能获得指标。使用 GitOps 时将副本数的管理权交给控制器。停用时显式设置要保留的 `replicaCount`。
- 发布后检查 `kubectl -n video get deployment,llmscaler`。JobSLO 模式再检查 `kubectl -n video get jobslorequirement`。在 Prometheus 中确认 `phanmovie_pool_ready_jobs`、`phanmovie_pool_executing_jobs` 和相应的 Deployment 指标均有数据。

## 可选网关路由

已安装 ModelRoute CRD 和相应网关控制器的集群可以叠加 [modelroute.yaml](../../deploy/modelroute.yaml)。默认关闭。示例将请求转到本 release 的 Router Service。将 `modelRoute.openrestyService`、`modelRoute.outputConfigMap` 改成网关实际的 `命名空间/名称`，并将 `server.config.publicBaseUrl` 改为客户端能访问的 HTTPS 地址，保留与 `modelRoute.route` 一致的路径前缀。确认网关的认证和访问控制策略后再对外提供服务。

```bash
helm template movie charts/phanmovie -n video -f video.local.yaml -f deploy/modelroute.yaml
```

## 可选提示词增强

[Qwen4 部署说明](../../deploy/qwen4/README.md) 包含独立 SGLang 服务、客户端配置、图文验证和可选扩缩容。在视频服务安装命令中按需追加 `-f deploy/qwen4/client.yaml`。默认不会向任何外部模型发出增强请求。

## 数据库升级与清理

升级到包含 [新版清理逻辑](../../app/cluster/cleanup.py) 的镜像时，沿用现有 Deployment 的滚动发布流程即可。无需单独运行迁移任务或手动开启清理。数据库连接要直连 PostgreSQL，或使用保证后端会话固定的会话池。事务级代理无法保证会话锁的归属。

- Server 启动先读取版本和系统目录。存量队列结构匹配时，首次升级只需创建 `pm_schema_version` 和 `pm_maintenance` 两张辅助表，登记版本并检查旧任务的池归属。后续启动只读检查。空库和结构缺失的旧库由一个进程持有事务锁 `65001401` 完成初始化或补齐。锁等待超时后回滚，依次间隔 2、4、8 秒重试。
- 新版各池共用一个清理执行者。执行者通过独立的自动提交连接持有会话排他锁 `65001403` 和共享锁 `65001402`。旧版清理使用 `65001402` 的事务排他锁，两版互相避让。混跑期间旧 Pod 仍可能先拿到锁，旧版长事务风险会持续到旧 Pod 退出。回滚到旧镜像时保留两张辅助表即可。
- 默认每 300 秒检查过期任务。用 `FOR UPDATE SKIP LOCKED` 每批标记最多 100 条 `purge`，提交后按配置归档并删除任务文件，最后按 ID 和 `phase='purge'` 删除记录。满批继续处理。中断后由下一轮重试，未完成的记录对查询不可见。每小时检查孤立的 `_scratch`、`_uploads`，每天清理请求归档。任务默认保留 24 小时。请求归档默认开启，保留当日及此前 30 个完整 UTC 日。要停止新增归档，在 `runtime.extraEnv` 中加入 `{name: PHANMOVIE_ARCHIVE_REQUESTS, value: "false"}`。已有归档仍会按期清理。
- 普通文件操作期间不持有数据库事务或 `pm_jobs` 表锁、行锁。仅删除单个共享上传文件时，尝试对 `65001402` 加会话排他锁，重新检查引用再删除。遇到并发注册引用则跳过。删除本身卡住时，带上传引用的提交仍可能等待该锁，受 API 锁超时限制。

下表的超时针对 SQL，和从连接池借连接的等待时间分开计算。提交、查询的借连接上限仍为 30 秒，Executor 接单仍为 2 秒。迁移和清理的事务空闲超时为 30 秒。

| 路径 | 等锁上限 | 单条 SQL 上限 |
| --- | ---: | ---: |
| 迁移 | 2 秒 | 60 秒 |
| 清理 | 1 秒 | 10 秒 |
| API 提交、查询 | 5 秒 | 15 秒 |
| 调度、预处理 | 3 秒 | 10 秒 |
| Executor | 2 秒 | 5 秒 |
| Server 就绪检查 | 1 秒 | 2 秒 |

发布后检查 `/readyz`、任务提交和查询。各 API 副本的 `/metrics` 从同一个库读取 `phanmovie_cleanup_*`，按 `kind` 查看最近成功时间、耗时、次数、清理量、失败和等锁超时，跨副本取最大值以避免重复计数。可用以下只读查询核对。删除文件期间，`phanmovie-cleanup` 会话应显示 `idle` 且 `xact_start` 为空。

```sql
SELECT kind, next_run, last_success, duration_s, runs, removed, failures, lock_timeouts
FROM pm_maintenance ORDER BY kind;
SELECT pid, state, xact_start, wait_event_type, wait_event
FROM pg_stat_activity WHERE application_name = 'phanmovie-cleanup';
```
