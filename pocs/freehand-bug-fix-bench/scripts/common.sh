#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT/.run"
LOG_DIR="$RUN_DIR/logs"
export PATH="$HOME/.local/bin:$PATH"
set -a
. "$ROOT/scripts/ports.env"
set +a

service_url() {
  echo "http://localhost:$1"
}

port_pid() {
  lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null | head -1 || true
}

wait_for_port() {
  local port="$1" tries=0
  while [ -z "$(port_pid "$port")" ]; do
    tries=$((tries + 1))
    if [ "$tries" -ge 60 ]; then
      echo "port $port did not open in 60s" >&2
      return 1
    fi
    sleep 1
  done
}

wait_for_free() {
  local port="$1" tries=0
  while [ -n "$(port_pid "$port")" ]; do
    tries=$((tries + 1))
    if [ "$tries" -ge 60 ]; then
      echo "port $port still busy after 60s" >&2
      return 1
    fi
    sleep 1
  done
}

require() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "missing $1: $2" >&2
    exit 1
  fi
}
