#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if running; then
  kill -TERM "$(cat "$pid_file")"
  for ((i=0;i<15;i++)); do
    if [ -z "$(port_pid)" ]; then break; fi
    sleep 1
  done
  [ -z "$(port_pid)" ] || fail "Port $FRONTEND remains busy"
fi
: > "$pid_file"
echo "Frontend stopped"
