#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "setup started"
require podman-compose
require mvn
require java
require bun
"$SCRIPTS/install-pstack-skills.sh"
podman-compose pull >"$LOGS/podman-pull.log" 2>&1 || fail "podman-compose pull failed, see $LOGS/podman-pull.log"
( cd "$ROOT/backend" && mvn -B -q -DskipTests dependency:go-offline ) || fail "maven could not resolve dependencies"
( cd "$ROOT/frontend" && bun install ) || fail "bun install failed"
log "setup done"
