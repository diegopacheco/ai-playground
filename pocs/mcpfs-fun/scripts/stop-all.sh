#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require podman
if podman container exists "$CONTAINER"; then
  podman rm -f -t 5 "$CONTAINER" >/dev/null
fi
log "$CONTAINER stopped"
