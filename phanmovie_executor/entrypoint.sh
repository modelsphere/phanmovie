#!/bin/sh
set -eu
if [ "${1:-executor}" != executor ]; then
  echo "Unknown executor role: $1" >&2
  exit 2
fi
exec python -m gunicorn -b "${PHANMOVIE_EXECUTOR_BIND:-0.0.0.0:8100}" -w 1 --threads 8 --timeout 0 \
  -c python:phanmovie_executor.gunicorn_config 'phanmovie_executor.executor:app_factory()'
