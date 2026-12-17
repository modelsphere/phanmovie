#!/usr/bin/env bash
set -euo pipefail
: "${PHANMOVIE_ENV_FILE:?path to the router Docker env file}"
exec docker run -d --network host --restart unless-stopped \
  --name "${PHANMOVIE_CONTAINER_NAME:-phanmovie-router}" \
  --stop-timeout "${PHANMOVIE_STOP_TIMEOUT:-60}" --env-file "$PHANMOVIE_ENV_FILE" \
  "${PHANMOVIE_ROUTER_IMAGE:-phanmovie-router:local}"
