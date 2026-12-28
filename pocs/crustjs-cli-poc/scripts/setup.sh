#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
require node
bun install --frozen-lockfile || fail "dependency install failed"
log "setup done"
