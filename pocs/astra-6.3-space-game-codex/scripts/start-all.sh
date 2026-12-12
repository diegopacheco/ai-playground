#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if ! running; then
  : > .run/port
  nohup node "$ROOT/scripts/serve.mjs" "$frontend" > .run/logs/frontend.log 2>&1 < /dev/null &
  pid=$!
  echo "$pid" > .run/frontend.pid
fi
for attempt in {1..15}; do
  if available; then service_url; exit 0; fi
  running || break
  sleep 1
done
cat .run/logs/frontend.log >&2
echo "Could not start Astra" >&2
exit 1
