#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
uv run ty check || fail "type check failed"
uv build -q || fail "build failed"
log "backend built into $ROOT/dist"
