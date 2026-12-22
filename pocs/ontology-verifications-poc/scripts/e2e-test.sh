#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if ! port_up "$(service_port frontend)" || ! port_up "$(service_port backend)"; then
  trap '"$SCRIPTS/stop-all.sh"' EXIT
  "$SCRIPTS/start-all.sh"
fi
( cd "$ROOT/frontend" && bunx playwright test ) || fail "e2e tests failed"
log "e2e tests passed"
