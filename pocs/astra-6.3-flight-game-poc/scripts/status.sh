#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
pid="$(port_pid)"
if running; then
  echo "frontend $FRONTEND UP $pid"
else
  echo "frontend $FRONTEND DOWN ${pid:--}"
fi
