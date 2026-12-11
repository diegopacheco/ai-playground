#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

for f in backend/src/*.js; do
  node --check "$f" || fail "syntax error in $f"
done
log "backend ok"
