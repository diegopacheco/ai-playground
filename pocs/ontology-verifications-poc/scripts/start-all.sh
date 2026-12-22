#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

start_bg backend "$ROOT/backend" uv run granian --interface asgi --factory --host 127.0.0.1 --port "$(service_port backend)" ontology_gate.server:create_app
wait_port_up "$(service_port backend)" 60 || fail "backend did not open its port, see .run/logs/backend.log"

start_bg frontend "$ROOT/frontend" bunx vite
wait_port_up "$(service_port frontend)" 60 || fail "frontend did not open its port, see .run/logs/frontend.log"

"$SCRIPTS/status.sh"

log "links"
for name in $(service_names); do
  printf "%-14s %s\n" "$name" "$(service_url "$name")"
done
printf "%-14s %s\n" "api" "$(service_url backend)/api/ontology"
