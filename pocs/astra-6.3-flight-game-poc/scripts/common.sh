#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/ports.env
mkdir -p .run/logs
pid_file=.run/frontend.pid
service_url() {
  printf "http://localhost:%s\n" "$FRONTEND"
}
port_pid() {
  lsof -nP -ti "tcp:$FRONTEND" -sTCP:LISTEN 2>/dev/null | head -1 || true
}
running() {
  [ -s "$pid_file" ] && [ "$(cat "$pid_file")" = "$(port_pid)" ] && curl -fsS "$(service_url)/mark.svg" | grep -q '112439'
}
fail() {
  echo "$*" >&2
  exit 1
}
