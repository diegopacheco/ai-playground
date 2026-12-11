#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/ports.env
URL="http://127.0.0.1:$WEB_PORT"
PID_FILE="$ROOT/.run/player.pid"
mkdir -p .run/logs
server_pid() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  read -r pid < "$PID_FILE"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  ps -p "$pid" -o command= | grep -Fq -- "-m http.server $WEB_PORT --bind 127.0.0.1 --directory $ROOT/site" || return 1
  printf '%s\n' "$pid"
}
