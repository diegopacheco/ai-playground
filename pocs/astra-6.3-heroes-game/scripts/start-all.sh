#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if ! running; then
  [ -z "$(port_pid)" ] || fail "Port $FRONTEND is busy"
  [ -f dist/index.html ] || ./scripts/build-all.sh
  nohup node node_modules/vite/bin/vite.js preview --port "$FRONTEND" --strictPort >.run/logs/game.log 2>&1 </dev/null &
  echo $! >.run/game.pid
  for ((i=0;i<20;i++)); do
    running && break
    kill -0 "$!" 2>/dev/null || fail "$(cat .run/logs/game.log)"
    sleep 1
  done
  running || fail "Game failed to start on $FRONTEND"
fi
service_url
