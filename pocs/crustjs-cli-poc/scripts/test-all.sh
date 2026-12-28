#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_setup
bun run typecheck || fail "type check failed"
for kind in unit integration e2e; do
  "$SCRIPTS/$kind-test.sh"
done
log "all tests passed"
