#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

stop_bg seatbook
port="$(service_port seatbook)"
if port_up "$port"; then
  fail "seatbook still listening on $port"
fi
log "stopped"
