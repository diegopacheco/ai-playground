#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
if pid=$(server_pid) && lsof -nP -a -p "$pid" -iTCP:"$WEB_PORT" -sTCP:LISTEN >/dev/null; then
  echo "Player $WEB_PORT UP ($pid)"
else
  echo "Player $WEB_PORT DOWN"
  exit 1
fi
