#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
out="$(bun test "$ROOT/tests" 2>&1)" || { printf "%s\n" "$out"; fail "unit tests failed"; }
printf "%s\n" "$out"
passed="$(printf "%s\n" "$out" | awk '$2=="pass"{print $1}' | tail -1)"
[ -n "$passed" ] && [ "$passed" -gt 0 ] || fail "0 unit tests ran"
log "unit tests passed: $passed"
