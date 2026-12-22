#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

( cd "$ROOT/backend" && uv run pytest tests/integration -q ) || fail "integration tests failed"
log "integration tests passed"
