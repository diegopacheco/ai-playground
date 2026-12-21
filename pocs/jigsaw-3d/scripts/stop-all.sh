#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

stop_bg frontend "$(service_port frontend)"
port="$(service_port frontend)"
if port_up "$port" && [ ! -f "$RUN/frontend.pid" ]; then
  log "port $port is held by a process this app did not start, leaving it alone"
fi
log "stopped"
