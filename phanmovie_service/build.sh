#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec docker build -f phanmovie_service/Dockerfile --build-arg "BASE_IMAGE=${PHANMOVIE_CPU_BASE:-python:3.12-slim-bookworm}" \
  -t "${PHANMOVIE_SERVICE_IMAGE:-phanmovie-service:local}" "$@" .
