#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

count_tests() {
  local out ran
  out="$1"
  ran="$(printf "%s\n" "$out" | sed -n 's/^Ran \([0-9]*\) tests.*/\1/p' | tail -1)"
  printf "%s\n" "${ran:-0}"
}

out="$(cd "$ROOT/backend" && bun test test/unit 2>&1)" || { printf "%s\n" "$out"; fail "backend unit tests failed"; }
backend="$(count_tests "$out")"
out="$(cd "$ROOT/frontend" && bun test src 2>&1)" || { printf "%s\n" "$out"; fail "frontend unit tests failed"; }
frontend="$(count_tests "$out")"
total=$((backend + frontend))
[ "$total" -gt 0 ] || fail "no unit tests ran"
log "unit tests passed: $total ($backend backend, $frontend frontend)"
