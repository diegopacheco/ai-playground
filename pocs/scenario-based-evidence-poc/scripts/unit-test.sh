#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ensure_setup
out="$(bun test tests 2>&1)" || { printf "%s\n" "$out"; fail "unit tests failed"; }
printf "%s\n" "$out"
passed="$(printf "%s\n" "$out" | awk '$2=="pass"{print $1}' | tail -1)"
[ "${passed:-0}" -gt 0 ] || fail "0 unit tests ran"
log "unit tests passed: $passed"
