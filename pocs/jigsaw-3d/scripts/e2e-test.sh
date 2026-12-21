#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
port=$(( $(service_port frontend) + 10 ))
port_up "$port" && fail "e2e port $port is busy"
SKIP_BLENDER=1 "$SCRIPTS/build-all.sh"
start_bg e2e bunx vite preview --port "$port"
trap 'stop_bg e2e "$port" >/dev/null' EXIT
wait_port_up "$port" 60 || fail "preview server did not open port $port, see $LOGS/e2e.log"
out="$(JIGSAW_URL="http://localhost:$port" bunx playwright test 2>&1)" || { printf "%s\n" "$out"; fail "e2e tests failed"; }
printf "%s\n" "$out"
passed="$(printf "%s\n" "$out" | awk '$2=="passed"{print $1}' | tail -1)"
[ -n "$passed" ] && [ "$passed" -gt 0 ] || fail "0 e2e tests ran"
log "e2e tests passed: $passed"
