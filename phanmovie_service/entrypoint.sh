#!/bin/sh
set -eu
case "${1:-service}" in
  service) exec python -m phanmovie_service.runtime ;;
  api) exec python -m gunicorn -c python:phanmovie_service.gunicorn_config -b "${PHANMOVIE_HOST:-0.0.0.0}:${PHANMOVIE_PORT:-8000}" -w "${PHANMOVIE_API_WORKERS:-2}" --threads 8 --timeout 0 'phanmovie_service.service:api()' ;;
  collect-access-log) exec python -m phanmovie_service.access_log_collector ;;
  prepare|schedule|maintenance|migrate|import-legacy) exec python -m phanmovie_service.main "$@" ;;
  *) echo "Unknown service role: $1" >&2; exit 2 ;;
esac
