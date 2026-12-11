#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

url="$(service_url backend)"
port_up "$(service_port backend)" || fail "the app is not running, run ./scripts/start-all.sh"
open "$url"
log "opened $url"
