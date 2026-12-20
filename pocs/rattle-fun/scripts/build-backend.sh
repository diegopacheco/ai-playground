#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[ -x "$ANTT_BIN" ] || fail "AnTT is not built, run ./scripts/setup.sh"
( cd "$ROOT/backend" && bunx tsc --noEmit ) || fail "backend typecheck failed"
log "backend built"
