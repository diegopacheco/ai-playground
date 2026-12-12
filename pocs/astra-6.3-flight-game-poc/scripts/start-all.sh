#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if ! running; then
  [ -z "$(port_pid)" ] || fail "Port $FRONTEND is already in use"
  [ -x node_modules/.bin/vite ] || fail "Run scripts/setup.sh first"
  nohup node_modules/.bin/vite --host localhost --port "$FRONTEND" --strictPort >.run/logs/frontend.log 2>&1 </dev/null &
  echo $! > "$pid_file"
  for ((i=0;i<30;i++)); do
    if running; then break; fi
    kill -0 "$(cat "$pid_file")" 2>/dev/null || fail "Start failed. See .run/logs/frontend.log"
    sleep 1
  done
  running || fail "No response from $(service_url)"
fi
service_url
