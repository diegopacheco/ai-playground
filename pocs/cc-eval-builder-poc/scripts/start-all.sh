#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
port="$(service_port seatbook)"
start_bg seatbook "$ROOT" env SEATBOOK_PORT="$port" uv run python -m seatbook
wait_port_up "$port" 60 || fail "seatbook did not open port $port, see $LOGS/seatbook.log"
"$SCRIPTS/status.sh"
log "links"
printf "%-14s %s\n" seatbook "$(service_url seatbook)/events"
