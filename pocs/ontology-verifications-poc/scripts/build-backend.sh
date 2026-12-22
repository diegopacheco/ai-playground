#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
( cd "$ROOT/backend" && uv sync && uv build --out-dir "$RUN/dist" ) || fail "backend build failed"
log "backend built"
