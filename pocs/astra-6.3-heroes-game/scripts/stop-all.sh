#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if running; then
  kill "$(cat .run/game.pid)"
  for ((i=0;i<10;i++)); do
    running || break
    sleep 1
  done
  if running; then fail "Game still running on $FRONTEND"; fi
fi
: >.run/game.pid
./scripts/status.sh
