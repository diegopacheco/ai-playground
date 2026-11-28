#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "tests started"

log "the project has no automated test suite, checking that the production build succeeds"
"$SCRIPTS/build-all.sh" || fail "build failed"

log "tests passed"
