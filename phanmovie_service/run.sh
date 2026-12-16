#!/usr/bin/env bash
set -euo pipefail
role=${1:-service}
case "$role" in
  service|api|prepare|schedule|maintenance|migrate|import-legacy) ;;
  *) echo "Unknown service role: $role" >&2; exit 2 ;;
esac
: "${PHANMOVIE_ENV_FILE:?path to a Docker env file}"
: "${PHANMOVIE_SHARED_DIR:?absolute shared output directory}"
: "${PHANMOVIE_MODELS_DIR:?absolute model tree including LoRAs}"
args=(--network host --env-file "$PHANMOVIE_ENV_FILE"
    --env "PHANMOVIE_OUTPUT_DIR=$PHANMOVIE_SHARED_DIR"
    --mount "type=bind,source=$PHANMOVIE_SHARED_DIR,target=$PHANMOVIE_SHARED_DIR"
    --mount "type=bind,source=$PHANMOVIE_MODELS_DIR,target=$PHANMOVIE_MODELS_DIR,readonly")
case "$role" in
  migrate|import-legacy) args+=(--rm) ;;
  *) args+=(-d --restart unless-stopped --stop-timeout "${PHANMOVIE_STOP_TIMEOUT:-60}" --name "${PHANMOVIE_CONTAINER_NAME:-phanmovie-$role}") ;;
esac
exec docker run "${args[@]}" "${PHANMOVIE_SERVICE_IMAGE:-phanmovie-service:local}" "$role"
