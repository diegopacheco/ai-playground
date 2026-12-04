#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
log "unit tests started"
bun test || fail "unit tests failed"
log "unit tests passed"
