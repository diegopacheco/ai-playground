#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require mvn
require bun
rm -rf "$ROOT/backend/target/surefire-reports"
( cd "$ROOT/backend" && mvn -B -q test ) || fail "backend unit tests failed"
require_tests "backend unit" "$(junit_count "$ROOT/backend/target/surefire-reports")"
out="$(cd "$ROOT/frontend" && bun run test 2>&1)" || { printf "%s\n" "$out" >&2; fail "frontend unit tests failed"; }
require_tests "frontend unit" "$(bun_count "$out")"
