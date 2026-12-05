#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require podman
if container_running; then
  log "$CONTAINER already running"
else
  podman image exists "$IMAGE" || "$SCRIPTS/build-backend.sh"
  podman rm -f "$CONTAINER" >/dev/null 2>&1 || true
  podman run -d --name "$CONTAINER" --device /dev/fuse --cap-add SYS_ADMIN --security-opt apparmor=unconfined --security-opt seccomp=unconfined "$IMAGE" >/dev/null
fi
if ! wait_mount_ready; then
  podman logs "$CONTAINER" >&2 || true
  fail "mcpfs mount did not become ready"
fi
log "mcpfs mounted at $CONTAINER:$MOUNT"
log "try: ./scripts/cli.sh ls $MOUNT/tools"
