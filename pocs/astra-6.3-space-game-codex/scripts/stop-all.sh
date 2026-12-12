#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if running; then
  kill -TERM "$pid"
  for attempt in {1..15}; do
    if ! running; then break; fi
    sleep 1
  done
  if running; then echo "Astra did not stop" >&2; exit 1; fi
fi
: > .run/frontend.pid
echo "Astra stopped"
