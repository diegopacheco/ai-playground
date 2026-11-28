#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "unit tests started"

require node
node --test "$ROOT"/tests/*.test.js || fail "unit tests failed"

log "unit tests passed"
