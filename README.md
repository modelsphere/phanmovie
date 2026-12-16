# Phanmovie

**Phai-M1** 是基于 **LTX-2.5** 进行后训练的视频生成模型。

Phanmovie 为 Phai-M1 提供异步视频生成 API。客户端提交文字、首尾帧或参考素材后，即可用任务 ID 查询进度并下载带音轨的 MP4。

图片和音频只接受 Base64。若素材来自远程链接，请由调用方或前置节点下载并编码后再提交。服务端不会下载输入素材。

| 输入 | 工作流 | 用途 |
|---|---|---|
| 文字、首帧或首尾帧 | `ti2vid_two_stages` | 默认两阶段生成 |
| 文字或首帧 | `dfr_high_quality` | 支持空间和时间放大 |
| 主体参考图、背景图、可选音频 | `dfr_msr` | 默认多主体参考生成 |
| 主体参考图、背景图、可选音频 | `msr_two_stages` | 两阶段多主体参考生成 |

[API 与请求示例](api.md) · [权重和环境变量](env.md) · [架构与数据生命周期](structure.md) · [Kubernetes 部署](charts/phanmovie/README.md)

Kubernetes 部署可按需开启[视频池自动扩缩容与网关路由](charts/phanmovie/README.md#视频池自动扩缩容)，也可单独部署 [Qwen4 提示词增强服务](deploy/qwen4/README.md)。这些功能默认关闭。

## 先在 CPU 上验证接口

需要 Python 3.11 或更高版本。以下命令从仓库根目录运行。测试使用临时文件、模拟推理和本地 HTTP 服务，无需模型权重。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests/test_router.py tests/test_v3.py tests/test_smoke_v3.py tests/test_model_check.py
```

要运行完整回归，安装 Helm 和 [Executor 依赖](phanmovie_executor/requirements.txt)，将 `PHANMOVIE_TEST_DATABASE_URL` 指向专用 PostgreSQL 测试库，再执行 `python -m pytest -ra`。数据库测试会创建和移除独立 schema。缺少依赖时，部分测试会跳过。

## 在 Linux 上启动一个双卡工作流池

以下示例使用 Docker 主机网络，一台机器运行一组 Service、Executor 及可选 Router。准备好可供容器访问的 PostgreSQL 数据库、两张可用的 NVIDIA GPU、容器 GPU 运行环境、只读权重树和可写输出目录。按实际显存和目标分辨率选择硬件。仓库不分发模型、LoRA 或参考素材。

### 1. 检查模型并构建镜像

请在 ModelScope 查看 [PhaiModelLab/Phai-M1](https://modelscope.cn/models/PhaiModelLab/Phai-M1)，并按[模型清单](env.md#模型清单)准备分文件权重。下列命令假设模型树位于 `/mnt/models`。检查脚本只核对路径和非空文件，无法判断张量格式或权重兼容性。

```bash
export PHANMOVIE_MODELS_DIR=/mnt/models
export PHANMOVIE_MODEL_ROOT="$PHANMOVIE_MODELS_DIR"
python -m scripts.check_models --workflow ti2vid_two_stages
./deploy/build.sh all
./phanmovie_router/build.sh
```

Service 和 Router 使用 Python 3.12。Executor 基于 NVIDIA PyTorch 镜像，在独立虚拟环境安装匹配的 PyTorch、CUDA 和 NATTEN 依赖。构建时需能拉取基础镜像并访问对应的 Python 软件源。

### 2. 配置运行环境

```bash
umask 077
cp -n deploy/example.env cluster.env
cp -n phanmovie_router/example.env router.env
export PHANMOVIE_ENV_FILE="$PWD/cluster.env"
export PHANMOVIE_SHARED_DIR="$PWD/outputs"
export PHANMOVIE_DEVICES=0,1
mkdir -p "$PHANMOVIE_SHARED_DIR"
```

编辑 `cluster.env`，填写数据库连接 `PHANMOVIE_DATABASE_URL` 和随机生成的共享令牌 `PHANMOVIE_INTERNAL_TOKEN`。可用 `openssl rand -hex 32` 生成令牌。检查文件里的模型路径与挂载位置一致。Docker 的 env 文件要求填写实际值，避免在文件里引用其他变量。

### 3. 启动并提交第一个任务

```bash
./deploy/run.sh migrate
./deploy/run.sh executor
./deploy/run.sh service
PHANMOVIE_ENV_FILE="$PWD/router.env" ./deploy/run.sh router
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8080/api/v3/contents/generations/config
python scripts/smoke_v3.py --url http://127.0.0.1:8080 --case t2v
```

等待 Service 就绪后再发请求。冒烟脚本会提交任务、轮询并下载结果到 `outputs/api_v3_smoke/`。不启用 Router 时可将 `cluster.env` 中的 `PHANMOVIE_PROXY_HOPS` 设为 0，直接使用 Service 的 8000 端口。示例只启动一个工作流池，扩展其他池时请配置独立地址、容器名称和 GPU 资源，或使用 Helm Chart。

## 数据与访问边界

- 本机示例使用回环地址。Router 与 Service 默认不做面向用户的 API 密钥校验。对外提供服务前，请在入口配置鉴权、下载权限、限流和反向代理，并限制素材下载的出站访问范围。
- Executor 的内部令牌只用于服务间通信。数据库、令牌、输入素材、任务输出、日志及本地配置请留在受控环境。
- 任务默认保留 24 小时。**请求归档默认开启**，提示词、改写结果和 Base64 解码后的原图按请求日期保留约 30 天。请限制归档目录的访问权限。若无需归档，在启动前设置 `PHANMOVIE_ARCHIVE_REQUESTS=false`。详见[配置说明](env.md)。
- 启用提示词增强后，请求文本和相关图片可能发往自行配置的模型服务。
- 源码、参考实现与模型权重的授权范围应分别核对。代码中的模型文件名用于说明所需格式，不代表随仓库提供这些文件。
