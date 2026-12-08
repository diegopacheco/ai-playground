#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

url="$(service_url frontend)/pstack"
port_up "$FRONTEND_PORT" || fail "frontend is not running on $FRONTEND_PORT, run ./scripts/start-all.sh first"
log "opening $url"
open_url "$url"
