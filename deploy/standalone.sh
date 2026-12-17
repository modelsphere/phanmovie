#!/usr/bin/env bash
# Single-host launcher. Each Compose project owns its network, credentials and database.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project=${PHANMOVIE_PROJECT:-phanmovie}
if [[ ! $project =~ ^[a-z0-9][a-z0-9_-]*$ ]]; then
  echo "Invalid PHANMOVIE_PROJECT" >&2
  exit 2
fi
action=${1:-up}
case "$action" in
  up|db|down|ps|logs|psql) ;;
  *) echo "Usage: $0 [up|db|down|ps|logs|psql]" >&2; exit 2 ;;
esac
export PHANMOVIE_MODELS_DIR=${PHANMOVIE_MODELS_DIR:-/mnt/models}
export PHANMOVIE_MODEL_ROOT=${PHANMOVIE_MODEL_ROOT:-$PHANMOVIE_MODELS_DIR}
export PHANMOVIE_SHARED_DIR=${PHANMOVIE_SHARED_DIR:-$PWD/outputs/$project}
if [[ $action == up ]]; then
  devices=${PHANMOVIE_DEVICES:-0,1}
  if [[ ! $devices =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ || ${devices%,*} == "${devices#*,}" ]]; then
    echo "PHANMOVIE_DEVICES must be two distinct GPU indices, e.g. 0,1" >&2
    exit 2
  fi
  export PM_GPU_0=${devices%,*} PM_GPU_1=${devices#*,}
  if [[ $PHANMOVIE_MODELS_DIR != /* || $PHANMOVIE_SHARED_DIR != /* || ! -d $PHANMOVIE_MODELS_DIR ]]; then
    echo "Set absolute directories for PHANMOVIE_MODELS_DIR and PHANMOVIE_SHARED_DIR. Weights must already exist." >&2
    exit 2
  fi
  # Linux realpath resolves symlinks before checking the writable bind mount.
  models=$(realpath "$PHANMOVIE_MODELS_DIR")
  shared=$(realpath -m "$PHANMOVIE_SHARED_DIR")
  private=$(realpath -m .phanmovie)
  if [[ $models == / || $shared == / || $models/ == "$shared/"* || $shared/ == "$models/"* ||
        $private/ == "$models/"* || $private/ == "$shared/"* ||
        $models/ == "$private/"* || $shared/ == "$private/"* ]]; then
    echo "Use separate directories for weights, outputs and .phanmovie credentials." >&2
    exit 2
  fi
  if [[ $PHANMOVIE_MODEL_ROOT != /* || $(realpath -m "$PHANMOVIE_MODEL_ROOT")/ != "$models/"* ]]; then
    echo "PHANMOVIE_MODEL_ROOT must be within PHANMOVIE_MODELS_DIR." >&2
    exit 2
  fi
fi
docker compose version >/dev/null
docker info >/dev/null
if [[ $action == up ]]; then
  mkdir -p "$PHANMOVIE_SHARED_DIR"
fi

state=".phanmovie/$project.env"
# Only the generated env file supplies these credentials. Never include them in command arguments.
unset PM_DB_PASSWORD PM_INTERNAL_TOKEN
if [[ ! -f $state ]]; then
  if [[ $action != up && $action != db ]] || docker volume inspect "${project}_pgdata" >/dev/null 2>&1; then
    echo "Missing $state. Restore the original credentials for an existing database." >&2
    exit 1
  fi
  (
    umask 077
    mkdir -p .phanmovie
    tmp=$(mktemp .phanmovie/bootstrap.XXXXXXXX)
    trap 'rm -f "$tmp"' EXIT
    password=$(openssl rand -hex 24)
    token=$(openssl rand -hex 32)
    printf 'PM_DB_PASSWORD=%s\nPM_INTERNAL_TOKEN=%s\n' "$password" "$token" > "$tmp"
    ln "$tmp" "$state"
  )
fi
compose=(docker compose -p "$project" --env-file "$state" -f deploy/compose.yaml)
case "$action" in
  db) exec "${compose[@]}" up -d --wait --wait-timeout 120 db ;;
  down|ps|logs) exec "${compose[@]}" "$action" ;;
  psql) exec "${compose[@]}" exec db psql -U phanmovie -d phanmovie ;;
esac

# Missing local images are built from the checkout. Explicit image references use Compose pull semantics.
if [[ -n ${PHANMOVIE_IMAGE_PREFIX:-} ]]; then
  prefix=${PHANMOVIE_IMAGE_PREFIX%/}
  tag=${PHANMOVIE_IMAGE_TAG:?set the published image version}
  export PHANMOVIE_SERVICE_IMAGE=${PHANMOVIE_SERVICE_IMAGE:-$prefix/phanmovie-server:$tag}
  export PHANMOVIE_GPU_IMAGE=${PHANMOVIE_GPU_IMAGE:-$prefix/phanmovie-executor:$tag}
  export PHANMOVIE_ROUTER_IMAGE=${PHANMOVIE_ROUTER_IMAGE:-$prefix/phanmovie-router:$tag}
fi
for component in service router executor; do
  case "$component" in
    router) image=${PHANMOVIE_ROUTER_IMAGE:-} ;;
    service) image=${PHANMOVIE_SERVICE_IMAGE:-} ;;
    executor) image=${PHANMOVIE_GPU_IMAGE:-} ;;
  esac
  if [[ -z $image ]] && ! docker image inspect "phanmovie-$component:local" >/dev/null 2>&1; then
    "./phanmovie_$component/build.sh"
  fi
  if [[ $component == service ]]; then
    # Use the image's Python and settings. Fail before building the much larger GPU image.
    "${compose[@]}" run --rm --no-deps -T --entrypoint python server \
      - --workflow ti2vid_two_stages < scripts/check_models.py
  fi
done
"${compose[@]}" up -d --wait --wait-timeout 600
address=$("${compose[@]}" port router 8080)
echo "Phanmovie ready at http://$address"
