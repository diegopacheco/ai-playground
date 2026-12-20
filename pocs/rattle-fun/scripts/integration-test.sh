#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[ -x "$ANTT_BIN" ] || fail "AnTT is not built, run ./scripts/setup.sh"
out="$(cd "$ROOT/backend" && bun test test/integration 2>&1)" || { printf "%s\n" "$out"; fail "integration tests failed"; }
ran="$(printf "%s\n" "$out" | sed -n 's/^Ran \([0-9]*\) tests.*/\1/p' | tail -1)"
[ "${ran:-0}" -gt 0 ] || fail "no integration tests ran"
log "integration tests passed: $ran (real AnTT: proofs, 5 planted bugs, simulations)"
