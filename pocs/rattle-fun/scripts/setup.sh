#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "setup started"
require git
require cargo
require rustup
require bun

if [ ! -d "$RATTLE_DIR/.git" ]; then
  mkdir -p "$ROOT/.deps"
  git clone https://github.com/anthropics/rattle "$RATTLE_DIR"
fi
( cd "$RATTLE_DIR" && git fetch --depth 1 origin "$RATTLE_COMMIT" >/dev/null 2>&1 || true; git checkout -q "$RATTLE_COMMIT" ) || fail "cannot check out rattle $RATTLE_COMMIT"

if [ ! -x "$ANTT_BIN" ]; then
  log "building AnTT, about 10 minutes the first time"
  ( cd "$RATTLE_DIR/antt" && cargo build --release -p antt -p antt-core ) || fail "AnTT build failed"
fi

( cd "$ROOT/backend" && bun install ) || fail "backend install failed"
( cd "$ROOT/frontend" && bun install ) || fail "frontend install failed"

for entry in ".run/" ".deps/"; do
  grep -qxF "$entry" "$ROOT/.gitignore" || printf "%s\n" "$entry" >>"$ROOT/.gitignore"
done

log "setup done"
