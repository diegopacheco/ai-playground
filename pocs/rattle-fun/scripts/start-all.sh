#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[ -x "$ANTT_BIN" ] || fail "AnTT is not built, run ./scripts/setup.sh"
log "starting"

export BACKEND_PORT="$(service_port backend)"
export FRONTEND_PORT="$(service_port frontend)"

start_bg backend "$ROOT/backend" bun run src/server.ts
wait_port_up "$BACKEND_PORT" 60 || fail "backend did not open port $BACKEND_PORT, see $LOGS/backend.log"
log "backend up on $(service_url backend)/api"

start_bg frontend "$ROOT/frontend" bun run dev
wait_port_up "$FRONTEND_PORT" 60 || fail "frontend did not open port $FRONTEND_PORT, see $LOGS/frontend.log"
log "frontend up on $(service_url frontend)"

"$SCRIPTS/status.sh"

log "links"
printf "%-14s %s\n" backend "$(service_url backend)/api/proofs"
printf "%-14s %s\n" frontend "$(service_url frontend)"
