#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

port="$(service_port backend)"
if port_up "$port" && ! { [ -f "$RUN/backend.pid" ] && kill -0 "$(cat "$RUN/backend.pid")" 2>/dev/null; }; then
  fail "port $port is used by another process (pid $(port_pid "$port"))"
fi
PORT="$port" start_bg backend node backend/src/main.js
wait_port_up "$port" 60 || fail "backend did not open port $port, see $LOGS/backend.log"
"$SCRIPTS/status.sh"
log "links"
printf "%-10s %s\n" ui "$(service_url backend)"
printf "%-10s %s\n" api "$(service_url backend)/api/seats"
