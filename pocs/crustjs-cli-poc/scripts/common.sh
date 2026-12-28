#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$ROOT/scripts"
LAUNCHER="$ROOT/.crust/root/bin/snip.js"
cd "$ROOT"

log() {
  printf "%s\n" "$*"
}

fail() {
  printf "ERROR: %s\n" "$*" >&2
  exit 1
}

require() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is required but not installed"
}

require_setup() {
  require bun
  require node
  [ -d "$ROOT/node_modules" ] || fail "dependencies are missing, run ./scripts/setup.sh first"
}

build_is_stale() {
  [ ! -f "$LAUNCHER" ] || [ -n "$(find src package.json bun.lock -newer "$LAUNCHER" -type f | head -1)" ]
}

build_if_stale() {
  if build_is_stale; then
    "$SCRIPTS/build-all.sh" >&2
  fi
}
