#!/usr/bin/env bash
set -euo pipefail
: "${PHANMOVIE_ENV_FILE:?path to a Docker env file}"
: "${PHANMOVIE_SHARED_DIR:?absolute shared output directory}"
: "${PHANMOVIE_MODELS_DIR:?absolute model tree including LoRAs}"
args=(--network host --env-file "$PHANMOVIE_ENV_FILE"
    --env "PHANMOVIE_OUTPUT_DIR=$PHANMOVIE_SHARED_DIR"
    --mount "type=bind,source=$PHANMOVIE_SHARED_DIR,target=$PHANMOVIE_SHARED_DIR"
    --mount "type=bind,source=$PHANMOVIE_MODELS_DIR,target=$PHANMOVIE_MODELS_DIR,readonly")
exec docker run "${args[@]}" --ipc host --gpus "\"device=${PHANMOVIE_DEVICES:?comma-separated physical GPU IDs}\"" \
  -d --restart unless-stopped --stop-timeout "${PHANMOVIE_STOP_TIMEOUT:-60}" \
  --name "${PHANMOVIE_CONTAINER_NAME:-phanmovie-executor}" "${PHANMOVIE_GPU_IMAGE:-phanmovie-executor:local}" executor
