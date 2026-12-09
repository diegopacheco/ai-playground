#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if [ -f "$RUN_DIR/app.pid" ]; then
  kill "$(cat "$RUN_DIR/app.pid")" 2>/dev/null || true
  rm -f "$RUN_DIR/app.pid"
fi
pid="$(port_pid "$APP")"
if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi
tries=30
while is_up "$APP" && [ "$tries" -gt 0 ]; do sleep 1; tries=$((tries - 1)); done
if is_up "$APP"; then echo "port $APP still busy" >&2; exit 1; fi
echo "app stopped"
