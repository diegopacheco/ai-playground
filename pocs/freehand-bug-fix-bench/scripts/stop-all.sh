#!/usr/bin/env bash
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if [ -f "$RUN_DIR/bench.pid" ]; then
  kill "$(cat "$RUN_DIR/bench.pid")" 2>/dev/null || true
  rm -f "$RUN_DIR/bench.pid"
fi
pid="$(port_pid "$BENCH")"
if [ -n "$pid" ]; then
  kill "$pid" 2>/dev/null || true
fi
wait_for_free "$BENCH"
echo "bench DOWN"
