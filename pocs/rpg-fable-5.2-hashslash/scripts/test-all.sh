#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "tests started"

"$SCRIPTS/unit-test.sh" || fail "unit tests failed"

log "tests passed"
