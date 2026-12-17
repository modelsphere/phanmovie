# Phanmovie

**[Phai-M1](https://modelscope.cn/models/PhaiModelLab/Phai-M1) is a video generation model post-trained on LTX-2.5.**

Phanmovie exposes an asynchronous API for Phai-M1. Submit a prompt, keyframes or reference media, then poll the task ID to download an MP4 with audio.

**Images and audio must be Base64-encoded.** If your inputs come from URLs, download and encode them in the client or upstream gateway. Phanmovie rejects remote media URLs.

| Input | Workflow | Use |
| --- | --- | --- |
| Text, first frame, or first and last frames | `ti2vid_two_stages` | Default two-stage generation |
| Text or first frame | `dfr_high_quality` | DFR with spatial and temporal upscaling |
| Subject or background images, optional audio | `dfr_msr` | Default multi-subject reference generation |
| Subject or background images, optional audio | `msr_two_stages` | Two-stage multi-subject reference generation |

[API reference and examples](api.md) · [Model files and environment variables](env.md) · [Architecture and data lifecycle](structure.md) · [Helm chart](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie)

## Single-host quick start

Use a Linux host with two NVIDIA GPUs, GPU support in Docker Engine, Docker Compose v2 with `up --wait` support, and OpenSSL. Download [Phai-M1](https://modelscope.cn/models/PhaiModelLab/Phai-M1) and arrange the files for `ti2vid_two_stages` as shown in the [model file list](env.md#model-files). The startup script checks file paths and sizes. It does not download weights.

Run these commands from the repository root. The defaults use GPUs 0 and 1 and read weights directly from the specified directory.

```bash
PHANMOVIE_MODELS_DIR=/mnt/models ./deploy/standalone.sh up
curl -fsS http://127.0.0.1:8080/api/v3/contents/generations/config
```

The script builds missing application images, creates a Docker bridge network, a persistent PostgreSQL volume and random credentials, then starts one two-GPU pool and the Router. The first build needs access to the base images and Python packages. For offline use, [preload the three application images and PostgreSQL](deploy/README.md#choosing-images).

```bash
./deploy/standalone.sh ps
./deploy/standalone.sh logs
./deploy/standalone.sh down
```

`down` preserves the database volume, output directory and credentials under `.phanmovie/`. Back up the credentials with the database and restrict access to both.

## Kubernetes deployment

The [Phanmovie chart](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie) lives alongside MiniMax H3 in `modelsphere/helm-charts`. It starts four workflow pools with two GPUs each. For two GPUs total, follow the [single-pool example](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#install-a-single-pool) and save your values in `video.local.yaml`.

- Prepare a shared read-write volume and make the model weights available to the GPU nodes. Set `models.root: "."` if the weights sit directly in the model mount.
- The chart uses **CloudNativePG** by default. Check that the `cnpg-rw` Secret in `middleware` belongs to the `phanmovie` role, or set `database.fromSecret` to the matching credentials.
- To connect to existing PostgreSQL, use `database.existingSecret` in the release namespace and set `database.existingSecretKey` if the URL key differs from `url`. A direct `database.url` takes precedence by default. Both options skip CNPG provisioning.
- Helm injects the connection URL and internal token. When upgrading, keep the same database to retain tasks. See [database configuration and upgrades](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#database).
- For a private registry, set `router.image.repository`, `server.image.repository` and `executor.image.repository`. Empty component tags use the chart's `appVersion`.

With both repositories in the same parent directory, preview the resources and then install from the Phanmovie repository root. With the default password lookup, offline rendering omits the database Secret. Use Helm with access to the target cluster for the install or upgrade.

```bash
helm template movie ../helm-charts/charts/phanmovie -n video -f video.local.yaml
helm upgrade --install movie ../helm-charts/charts/phanmovie -n video --create-namespace -f video.local.yaml
```

Once the chart is published, you can also install it from the Helm repository. Check the available versions, Kubernetes context and image references first.

```bash
helm repo add modelsphere https://modelsphere.github.io/helm-charts
helm repo update modelsphere
helm search repo modelsphere/phanmovie --versions
helm upgrade --install movie modelsphere/phanmovie --version 0.1.0 -n video --create-namespace -f video.local.yaml
```

[Pool autoscaling](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#autoscaling), [gateway routing](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#modelroute) and the separate [Qwen4 prompt enhancement service](deploy/qwen4/README.md) are optional and disabled by default.

## CPU tests

Run the following commands with Python 3.11 or later. These tests use temporary files, simulated inference and local HTTP servers. They require no model weights.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests/test_router.py tests/test_v3.py tests/test_smoke_v3.py tests/test_model_check.py
```

For the full suite, install Helm and the [Executor dependencies](phanmovie_executor/requirements.txt), set `PHANMOVIE_TEST_DATABASE_URL` to a dedicated PostgreSQL test database and run `python -m pytest -ra`. Database tests create and drop isolated schemas. Tests with missing dependencies may be skipped.

## Docker with external PostgreSQL and host networking

This manual setup runs one Server, one Executor and an optional Router on a single machine. Prepare a PostgreSQL database accessible from the containers, two NVIDIA GPUs, a GPU container runtime, read-only weights and a writable output directory. Check GPU memory against the target resolution. Model weights, LoRAs and reference media are supplied separately.

### 1. Check the weights and build the images

Use the [model file list](env.md#model-files) to arrange the files from [ModelScope](https://modelscope.cn/models/PhaiModelLab/Phai-M1). This example places the weights directly under `/mnt/models`. The check confirms that files exist and are nonempty. It cannot verify tensor formats or weight compatibility.

```bash
export PHANMOVIE_MODELS_DIR=/mnt/models
export PHANMOVIE_MODEL_ROOT="$PHANMOVIE_MODELS_DIR"
python -m scripts.check_models --workflow ti2vid_two_stages
./deploy/build.sh all
./phanmovie_router/build.sh
```

The Server and Router use Python 3.12. The Executor uses an NVIDIA PyTorch base image and a separate virtual environment with matching PyTorch, CUDA and NATTEN dependencies. The build needs access to the base images and Python package sources.

### 2. Configure the environment

```bash
umask 077
cp -n deploy/example.env cluster.env
cp -n phanmovie_router/example.env router.env
export PHANMOVIE_ENV_FILE="$PWD/cluster.env"
export PHANMOVIE_SHARED_DIR="$PWD/outputs"
export PHANMOVIE_DEVICES=0,1
mkdir -p "$PHANMOVIE_SHARED_DIR"
```

In `cluster.env`, set `PHANMOVIE_DATABASE_URL` and a shared `PHANMOVIE_INTERNAL_TOKEN`. Generate the token with `openssl rand -hex 32`. Check that the model paths match the container mounts. For the layout above, set `PHANMOVIE_MODEL_ROOT=/mnt/models` in `cluster.env`. Use literal values in Docker environment files because references to other variables will not expand.

### 3. Start the services and submit a task

```bash
./deploy/run.sh migrate
./deploy/run.sh executor
./deploy/run.sh service
PHANMOVIE_ENV_FILE="$PWD/router.env" ./deploy/run.sh router
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8080/api/v3/contents/generations/config
python scripts/smoke_v3.py --url http://127.0.0.1:8080 --case t2v
```

Wait for the Server to become ready before submitting a task. The smoke test polls the task and saves the result under `outputs/api_v3_smoke/`. If you omit the Router, set `PHANMOVIE_PROXY_HOPS=0` in `cluster.env` and use the Server on port 8000. To add workflow pools, allocate separate addresses, container names and GPUs or deploy with Helm.

## Data and access controls

- The examples use loopback addresses. The Router and Server do not check client API keys by default. Before exposing them, configure authentication, download permissions, rate limits and a reverse proxy. Restrict outbound connections from containers.
- The Executor token authenticates service-to-service calls. Restrict access to the database, tokens, inputs, generated files, logs and local configuration.
- Tasks expire after 24 hours by default. **Request archiving is enabled by default.** The archive keeps prompts, rewrites and decoded source images for the current UTC day and the previous 30 days. Limit access to the archive directory. Set `PHANMOVIE_ARCHIVE_REQUESTS=false` before startup to stop creating archives. See [service settings](env.md#service-settings).
- Prompt enhancement can send text and images to the model service you configure.
- Check the licenses for the source code, reference implementations and model weights separately. Model filenames describe expected inputs. The repository does not include those files.
