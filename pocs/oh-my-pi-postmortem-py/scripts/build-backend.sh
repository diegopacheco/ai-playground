#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
uv sync
uv run ty check src tests
uv build --quiet
log "backend built"
