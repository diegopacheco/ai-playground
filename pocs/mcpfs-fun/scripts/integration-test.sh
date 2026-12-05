#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require podman
"$SCRIPTS/start-all.sh"
podman exec "$CONTAINER" /app/container/check.sh
