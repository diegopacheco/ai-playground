#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
require claude
uv sync
claude --version >/dev/null || fail "claude CLI is not working, run claude once and log in with your subscription"
log "setup done"
