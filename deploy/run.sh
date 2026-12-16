#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$0")/..
case "${1:?specify a deployment role}" in
  router) exec "$root/phanmovie_router/run.sh" ;;
  executor) exec "$root/phanmovie_executor/run.sh" ;;
  *) exec "$root/phanmovie_service/run.sh" "$@" ;;
esac
