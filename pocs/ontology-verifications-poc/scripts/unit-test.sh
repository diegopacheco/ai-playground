#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

( cd "$ROOT/backend" && uv run pytest tests/unit -q ) || fail "backend unit tests failed"
( cd "$ROOT/frontend" && bun run test ) || fail "frontend unit tests failed"
log "unit tests passed"
