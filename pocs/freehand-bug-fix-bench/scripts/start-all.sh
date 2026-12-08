#!/usr/bin/env bash
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$ROOT"
mkdir -p "$LOG_DIR"
if [ -z "$(port_pid "$BENCH")" ]; then
  BENCH_PORT="$BENCH" nohup uv run granian --interface asgi --host 127.0.0.1 --port "$BENCH" bench.main:app > "$LOG_DIR/bench.log" 2>&1 &
  echo $! > "$RUN_DIR/bench.pid"
  wait_for_port "$BENCH"
fi
echo "bench UP $(service_url "$BENCH")"
