#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${PHANMOVIE_GPU_BASE:-}" ]]; then
  set -- --build-arg "BASE_IMAGE=${PHANMOVIE_GPU_BASE}" "$@"
fi
exec docker build -f phanmovie_executor/Dockerfile \
  -t "${PHANMOVIE_GPU_IMAGE:-phanmovie-executor:local}" "$@" .
