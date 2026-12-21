#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
[ -d "$ROOT/node_modules" ] || "$SCRIPTS/setup.sh"
bunx tsc --noEmit -p "$ROOT"
bunx vite build
log "frontend built into dist/"
