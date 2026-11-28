#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "tests started"

require bun
bun run typecheck || fail "typecheck failed"
"$SCRIPTS/unit-test.sh" || fail "unit tests failed"
"$SCRIPTS/build-all.sh" || fail "build failed"

log "tests passed"
