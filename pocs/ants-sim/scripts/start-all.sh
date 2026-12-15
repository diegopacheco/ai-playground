#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
port="$(service_port frontend)"
if port_up "$port" && ! pid_alive frontend; then
  fail "port $port is used by another process"
fi
[ -d "$ROOT/node_modules" ] || "$SCRIPTS/setup.sh"
start_bg frontend bunx vite --port "$port" --strictPort
wait_port_up "$port" 60 || fail "frontend did not open port $port, see $LOGS/frontend.log"
"$SCRIPTS/status.sh"
log "links"
for name in $(service_names); do
  printf "%-10s %s\n" "$name" "$(service_url "$name")"
done
