# Deployment and image releases

Run commands from the Phanmovie repository root. [Docker Compose](compose.yaml) starts one `ti2vid_two_stages` pool. For Kubernetes, use the [Phanmovie Helm chart](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie).

## Kubernetes with standalone PostgreSQL

With both repositories in the same parent directory, copy the
[standalone example](https://github.com/modelsphere/helm-charts/blob/main/charts/phanmovie/examples/standalone.yaml)
from the chart repository. Edit the copy for your cluster.

```bash
cp -n ../helm-charts/charts/phanmovie/examples/standalone.yaml video.local.yaml
```

The example sets `database.standalone.enabled: true`. Helm creates PostgreSQL,
random credentials and a persistent volume. If your default StorageClass cannot
provision both volumes, set `database.standalone.storageClass` for the database
(ReadWriteOnce) and `sharedStorage.storageClass` for the output files (ReadWriteMany).

Configure a [prompt enhancer](../env.md#prompt-enhancement) in `server.enhancerEnv` for each pool. The [Qwen4 example](qwen4/README.md#3-connect-phanmovie) shows how to reference a Kubernetes Secret.

Place [the required files](../env.md#model-files) directly under the model directory,
including the Phai-M1 transformer specified by `PHANMOVIE_TRANSFORMER`. Set `executor.nodeSelector`
if only some GPU nodes have those files. Follow the [Helm install command](../README.md#kubernetes-deployment).
With the above values, you can test through a local connection.

```bash
kubectl -n video port-forward svc/movie-router 8080:8080
```

In a second terminal, run `python scripts/smoke_v3.py --url http://127.0.0.1:8080 --case t2v --duration 2`.

If you have an existing database, replace the `database` section with
`database: {existingSecret: video-postgres, existingSecretKey: url}`. Keep the
Secret in the release namespace and supply the complete connection URL. For
CloudNativePG, use the [chart defaults or a password Secret](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie#cloudnativepg-defaults).
Changing the source does not transfer any tasks.

## Run PostgreSQL on its own

You can start the database before preparing GPUs, model weights or application images. Install Docker Engine, Docker Compose v2 and OpenSSL.

```bash
./deploy/standalone.sh db
./deploy/standalone.sh psql
```

In psql, run `SELECT version();` to check the connection and `\q` to quit. The default image is `postgres:16-alpine`. The user and database are both named `phanmovie`. Compose creates a project network and the application connects to `db:5432`. The database port stays inside that network.

The first `db` or `up` command generates a database password and internal token in `.phanmovie/<project>.env` with permissions `0600`. Back up the credentials together with the database volume. If the volume exists but the credentials are missing, the script stops so you can restore the original file. Keep the output of `docker compose config` private because it contains expanded credentials.

## Start the full service

Configure the NVIDIA container runtime on a Linux x86-64 host. Prepare the [model files](../env.md#model-files) under `/mnt/models`. If the weights are in a subdirectory, set `PHANMOVIE_MODEL_ROOT` to its absolute path.

The standalone launcher uses `deploy/compose.yaml`. Add `env_file: ./enhancer.env` under `services.server` alongside `environment` in your local copy. Put the [enhancer settings](../env.md#prompt-enhancement) in `deploy/enhancer.env` and restrict the file to its owner. Use an endpoint reachable from the Server container. A healthy deployment can still reject every task if the enhancer is missing.

```bash
export PHANMOVIE_MODELS_DIR=/mnt/models
export PHANMOVIE_DEVICES=0,1
./deploy/standalone.sh up
./deploy/standalone.sh ps
curl -fsS http://127.0.0.1:8080/readyz
```

The script checks model files using the Server image and waits for the database, Server, Executor and Router to become ready. Only the Router port is published on the host loopback address. To verify actual inference and weight compatibility, install the [client dependencies](../README.md#cpu-tests) and run `python scripts/smoke_v3.py --url http://127.0.0.1:8080 --case t2v`.

| Environment variable | Default and purpose |
| --- | --- |
| `PHANMOVIE_PROJECT` | `phanmovie`. Determines container, network, volume and credential filenames. Keep this value consistent for the lifetime of the deployment. |
| `PHANMOVIE_ROUTER_PORT` | `8080`, bound to `127.0.0.1` on the host. |
| `PHANMOVIE_DEVICES` | `0,1`. Select two distinct host GPUs. They appear as `0,1` inside the container. |
| `PHANMOVIE_MODELS_DIR` | `/mnt/models`. Mounted read-only at the same path. |
| `PHANMOVIE_MODEL_ROOT` | Defaults to `PHANMOVIE_MODELS_DIR`. Can point to a subdirectory. |
| `PHANMOVIE_SHARED_DIR` | `outputs/<project>` under the repository. To override it, use an absolute path separate from models and credentials. |
| `PHANMOVIE_ARCHIVE_REQUESTS` | `true`. Archives prompts and decoded images by date. See [data and access controls](../README.md#data-and-access-controls). |
| `PHANMOVIE_SERVICE_DISABLE_PROMPT_ENHANCEMENT` | `false`. Set to `true` in the launcher's environment only for [tests without a Server rewrite](../env.md#prompt-enhancement). |
| `PHANMOVIE_POSTGRES_IMAGE` | `postgres:16-alpine`. You can preload an equivalent image. Plan a data migration before changing PostgreSQL major versions. |

Use `./deploy/standalone.sh logs` to inspect logs. Run `./deploy/standalone.sh down` to remove containers and the project network while preserving the database volume, output and credentials. See [manual deployment](../README.md#docker-with-external-postgresql-and-host-networking) for host networking and external PostgreSQL.

## Choosing images

The script reuses local images and builds any that are missing. After a source update, run `./deploy/build.sh all` and `./phanmovie_router/build.sh` to rebuild the images before running `up`.

| Component | Local image | Published name | Individual override |
|---|---|---|---|
| Router | `phanmovie-router:local` | `phanmovie-router` | `PHANMOVIE_ROUTER_IMAGE` |
| Server | `phanmovie-service:local` | `phanmovie-server` | `PHANMOVIE_SERVICE_IMAGE` |
| Executor | `phanmovie-executor:local` | `phanmovie-executor` | `PHANMOVIE_GPU_IMAGE` |

After publication, set a common repository prefix and version for all three images. This example uses Docker Hub. You can substitute `ghcr.io/modelsphere` or a private registry prefix. Individual overrides take precedence.

```bash
export PHANMOVIE_IMAGE_PREFIX=4pdosc
export PHANMOVIE_IMAGE_TAG=0.1.1
./deploy/standalone.sh up
```

For offline use, import matching versions of the three application images and the PostgreSQL image in advance. Check that your local tags match the configuration. Pin versions to avoid unexpected pulls of `latest`.

## Release sequence

1. In `modelsphere/phanmovie`, configure `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` with write access to the three `4pdosc` repositories. GHCR uses the workflow's `GITHUB_TOKEN` with `packages: write`. The Executor includes CUDA and PyTorch. Set the repository variable `PHANMOVIE_EXECUTOR_RUNNER` to a Linux x86-64 runner label with enough disk space, or check the [capacity of the default runner](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), `ubuntu-latest`.
2. Pull requests run [tests](../.github/workflows/test.yml), build the Router and Server, and check the Executor Dockerfile. After tests pass on `main` or a version tag, the [release workflow](../.github/workflows/release.yml) builds the three `linux/amd64` images and pushes them to Docker Hub and GHCR. Main builds use `<version>-git<short-sha>`. A prerelease such as `v0.1.1-rc1` publishes only the candidate tag. A stable tag such as `v0.1.1` publishes the version and updates `latest`. The three-part version must match [pyproject.toml](../pyproject.toml).
3. Verify that all three versioned images can be pulled anonymously from Docker Hub. For public GHCR images, check [package visibility](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).
4. In [helm-charts](https://github.com/modelsphere/helm-charts/tree/main/charts/phanmovie), set `Chart.yaml`'s `appVersion` to the released image version and increment the chart `version`. Empty `router.image.tag`, `server.image.tag` and `executor.image.tag` values inherit `appVersion`. Change `image.repository` in the relevant component only if its registry or repository changes. The chart repository runs its own rendering tests, image checks and publication workflow.
