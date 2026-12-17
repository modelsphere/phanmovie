#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec docker build -t "${PHANMOVIE_ROUTER_IMAGE:-phanmovie-router:local}" "$@" .
