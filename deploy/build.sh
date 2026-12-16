#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-all}" in
  all) phanmovie_service/build.sh && exec phanmovie_executor/build.sh ;;
  service) exec phanmovie_service/build.sh ;;
  executor) exec phanmovie_executor/build.sh ;;
  *) echo "Usage: $0 [service|executor|all]" >&2; exit 2 ;;
esac
