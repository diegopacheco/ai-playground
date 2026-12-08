#!/usr/bin/env bash
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
pid="$(port_pid "$BENCH")"
if [ -n "$pid" ]; then
  echo "bench $BENCH UP pid=$pid $(service_url "$BENCH")"
else
  echo "bench $BENCH DOWN"
fi
