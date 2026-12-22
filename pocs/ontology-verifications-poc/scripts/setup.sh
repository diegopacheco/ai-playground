#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
require bun

log "installing backend"
( cd "$ROOT/backend" && uv sync )
log "installing frontend"
( cd "$ROOT/frontend" && bun install && bunx playwright install chromium )
log "setup done"
