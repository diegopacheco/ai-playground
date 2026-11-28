#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "frontend build started"

require bun
[ -d "$ROOT/node_modules" ] || fail "dependencies are missing, run ./scripts/setup.sh first"
bun run build || fail "frontend build failed"

log "frontend build done"
