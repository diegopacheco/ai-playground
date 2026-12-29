#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_setup
port="$(service_port frontend)"
if port_up "$port" && ! pid_alive frontend; then
  fail "port $port is used by another process"
fi
start_bg frontend node_modules/.bin/vite --port "$port"
wait_port "$port" up || fail "frontend did not open port $port, see .run/logs/frontend.log"
"$SCRIPTS/status.sh"
log "links"
for name in $(service_names); do
  printf "%-10s %s\n" "$name" "$(service_url "$name")"
done
