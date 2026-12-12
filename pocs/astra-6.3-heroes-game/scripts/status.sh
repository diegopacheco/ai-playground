#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if running; then
  echo "Game $FRONTEND UP $(port_pid)"
else
  echo "Game $FRONTEND DOWN -"
fi
