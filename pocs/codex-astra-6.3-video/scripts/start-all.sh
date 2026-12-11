#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
if ! server_pid >/dev/null; then
  [[ -s site/media/porto-alegre.webm ]] || { echo "Build the film first" >&2; exit 1; }
  nohup python3 -m http.server "$WEB_PORT" --bind 127.0.0.1 --directory "$ROOT/site" >.run/logs/player.log 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$PID_FILE"
  for ((i=0; i<15; i++)); do
    kill -0 "$pid" 2>/dev/null || { cat .run/logs/player.log >&2; exit 1; }
    if lsof -nP -a -p "$pid" -iTCP:"$WEB_PORT" -sTCP:LISTEN >/dev/null && curl -fsS -o /dev/null "$URL/"; then break; fi
    sleep 1
  done
fi
scripts/status.sh
echo "$URL"
if [[ "${1:-}" == "--wait" && -n "${pid:-}" ]]; then
  wait "$pid"
fi
