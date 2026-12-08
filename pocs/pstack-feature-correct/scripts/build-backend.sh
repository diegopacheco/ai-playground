#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require mvn
( cd "$ROOT/backend" && mvn -B -q -DskipTests package ) || fail "backend build failed"
log "backend built: backend/target/pstack-library-1.0.0.jar"
