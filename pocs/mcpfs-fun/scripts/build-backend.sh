#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require podman
podman build -t "$IMAGE" "$ROOT"
log "built $IMAGE"
