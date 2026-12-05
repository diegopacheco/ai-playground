#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require uv
require podman
(cd "$SERVER" && uv sync)
podman machine inspect >/dev/null 2>&1 || log "podman machine not found, on Linux this is fine"
log "setup done"
