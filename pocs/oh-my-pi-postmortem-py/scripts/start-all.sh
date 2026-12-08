#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
port="$(service_port app)"
if port_up "$port"; then
  log "app already listening on $port"
else
  start_bg app "$ROOT" env PORT="$port" ENGINE="${ENGINE:-omp}" uv run granian --interface asgi --host 127.0.0.1 --port "$port" postmortem.main:app
  wait_port_up "$port" 60 || fail "app did not open port $port, see $LOGS/app.log"
fi
"$SCRIPTS/status.sh"
log "links"
for name in $(service_names); do
  printf "%-14s %s\n" "$name" "$(service_url "$name")"
done
