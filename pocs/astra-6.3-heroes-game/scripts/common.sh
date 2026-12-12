#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/ports.env
mkdir -p .run/logs
service_url() {
  printf 'http://localhost:%s\n' "$FRONTEND"
}
port_pid() {
  lsof -tiTCP:"$FRONTEND" -sTCP:LISTEN 2>/dev/null | head -1 || true
}
running() {
  [ -s .run/game.pid ] && [ "$(cat .run/game.pid)" = "$(port_pid)" ]
}
fail() {
  echo "$*" >&2
  exit 1
}
