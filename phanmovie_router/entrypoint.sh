#!/bin/sh
set -eu
exec python -m gunicorn -b "${PHANMOVIE_HOST:-0.0.0.0}:${PHANMOVIE_ROUTER_PORT:-8080}" \
  -w "${PHANMOVIE_API_WORKERS:-2}" --threads 8 --timeout 0 'phanmovie_router.server:create_app()'
