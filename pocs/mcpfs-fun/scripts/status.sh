#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require podman
if container_running && mount_ready; then
  log "mcpfs $CONTAINER:$MOUNT UP pid $(podman inspect -f '{{.State.Pid}}' "$CONTAINER")"
else
  log "mcpfs $CONTAINER:$MOUNT DOWN"
fi
