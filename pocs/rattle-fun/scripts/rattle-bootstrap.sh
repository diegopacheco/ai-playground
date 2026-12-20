#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require podman
if ! podman image exists "$RATTLE_IMAGE"; then
  podman build --platform linux/amd64 --build-arg RATTLE_COMMIT="$RATTLE_COMMIT" -t "$RATTLE_IMAGE" "$ROOT/rattle-builder" || fail "builder image failed"
fi
if podman container exists "$RATTLE_CONTAINER"; then
  podman start "$RATTLE_CONTAINER" >/dev/null
  if podman exec "$RATTLE_CONTAINER" test -x /src/rattle/rattle/build/rattle; then
    log "rattle compiler already built"
    exit 0
  fi
  if podman exec "$RATTLE_CONTAINER" pgrep -f bootstrap.sh >/dev/null 2>&1; then
    log "bootstrap already running, follow it with: podman exec $RATTLE_CONTAINER tail -f /src/bootstrap.log"
    exit 0
  fi
else
  podman run -d --name "$RATTLE_CONTAINER" --platform linux/amd64 --memory 44g "$RATTLE_IMAGE" >/dev/null || fail "cannot start $RATTLE_CONTAINER"
fi
podman exec -d "$RATTLE_CONTAINER" bash -c "cd /src/rattle/antt && rustup target add x86_64-unknown-linux-musl > /src/bootstrap.log 2>&1 && cd /src/rattle/rattle && ./bootstrap.sh >> /src/bootstrap.log 2>&1; echo \$? > /src/bootstrap.exit"
log "bootstrap started in $RATTLE_CONTAINER, it takes hours; follow it with: podman exec $RATTLE_CONTAINER tail -f /src/bootstrap.log"
