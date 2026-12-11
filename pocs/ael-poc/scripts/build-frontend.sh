#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

node --check frontend/app.js || fail "syntax error in frontend/app.js"
[ -f frontend/index.html ] || fail "frontend/index.html is missing"
log "frontend ok"
