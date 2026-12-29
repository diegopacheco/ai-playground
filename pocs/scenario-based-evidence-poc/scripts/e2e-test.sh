#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

port=$(( $(service_port frontend) + 10 ))
port_up "$port" && fail "e2e port $port is busy"
"$SCRIPTS/build-all.sh"
start_bg e2e node_modules/.bin/vite preview --port "$port"
trap 'stop_bg e2e "$port"' EXIT
wait_port "$port" up || fail "preview server did not open port $port, see .run/logs/e2e.log"
out="$(NOTES_URL="http://localhost:$port" bunx playwright test 2>&1)" || { printf "%s\n" "$out"; fail "e2e tests failed"; }
printf "%s\n" "$out"
passed="$(printf "%s\n" "$out" | awk '$2=="passed"{print $1}' | tail -1)"
[ "${passed:-0}" -gt 0 ] || fail "0 e2e tests ran"
log "e2e tests passed: $passed"
