#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "ontology"
"$SCRIPTS/cli.sh" lint || fail "ontology lint failed"

log "backend"
( cd "$ROOT/backend" && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src tests ) || fail "backend lint failed"

log "frontend"
( cd "$ROOT/frontend" && bun run typecheck && bun run lint ) || fail "frontend lint failed"
log "lint passed"
