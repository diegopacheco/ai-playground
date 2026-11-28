#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "frontend build started"

[ -x "$ROOT/node_modules/.bin/vite" ] || fail "dependencies are missing, run ./scripts/setup.sh first"
"$ROOT/node_modules/.bin/vite" build || fail "frontend build failed"

log "frontend build done"
