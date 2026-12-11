#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
if pid=$(server_pid); then
  kill "$pid"
  for ((i=0; i<10; i++)); do
    server_pid >/dev/null || break
    sleep 1
  done
  if server_pid >/dev/null; then echo "Server is still running" >&2; exit 1; fi
fi
rm -f "$PID_FILE"
echo "Player stopped"
