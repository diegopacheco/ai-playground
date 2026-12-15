#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

url="$(service_url frontend)"
port_up "$(service_port frontend)" || log "frontend is DOWN, run ./scripts/start-all.sh first"
if command -v open >/dev/null 2>&1; then open "$url"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$url"; else fail "open $url manually"; fi
