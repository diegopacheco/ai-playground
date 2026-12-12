#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p .run/logs
source scripts/ports.env
pid="$(cat .run/frontend.pid 2>/dev/null || true)"
service_url() {
  printf 'http://127.0.0.1:%s\n' "$(cat .run/port)"
}
running() {
  [[ "$pid" =~ ^[0-9]+$ ]] && ps -p "$pid" -o command= | grep -Fq "node $ROOT/scripts/serve.mjs "
}
available() {
  running && [[ -s .run/port ]] && curl -fsS --max-time 1 "$(service_url)" >/dev/null 2>&1
}
