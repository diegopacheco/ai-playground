#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "starting"
start_db

[ -f "$ROOT/backend/target/pstack-library-1.0.0.jar" ] || "$SCRIPTS/build-backend.sh"
start_bg backend "$ROOT/backend" java -jar target/pstack-library-1.0.0.jar
wait_port_up "$BACKEND_PORT" 60 || fail "backend did not open port $BACKEND_PORT, see $LOGS/backend.log"
log "backend up on $(service_url backend)/api"

start_bg frontend "$ROOT/frontend" bun run dev
wait_port_up "$FRONTEND_PORT" 60 || fail "frontend did not open port $FRONTEND_PORT, see $LOGS/frontend.log"
log "frontend up on $(service_url frontend)"

"$SCRIPTS/status.sh" || true

log "links"
printf "%-10s %s\n" frontend "$(service_url frontend)"
printf "%-10s %s\n" pstack "$(service_url frontend)/pstack"
printf "%-10s %s\n" backend "$(service_url backend)/api"
printf "%-10s %s\n" postgres "$(service_url postgres)"
