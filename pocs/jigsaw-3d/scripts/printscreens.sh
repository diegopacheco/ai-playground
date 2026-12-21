#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
port="$(service_port frontend)"
port_up "$port" || fail "frontend is not running on $port, run ./scripts/start-all.sh first"
mkdir -p "$ROOT/printscreens"
JIGSAW_URL="$(service_url frontend)" bun "$ROOT/e2e/printscreens.ts" "$ROOT/printscreens"
log "printscreens written to printscreens/"
