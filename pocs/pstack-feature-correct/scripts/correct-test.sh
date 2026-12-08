#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require mvn
require bun
rm -rf "$ROOT/backend/target/surefire-reports"
( cd "$ROOT/backend" && mvn -B -q test -Dtest='CorrectRulesTest,ArchitectureTest' -Dsurefire.failIfNoSpecifiedTests=false ) || fail "backend correct checks failed"
require_tests "backend correct checks" "$(junit_count "$ROOT/backend/target/surefire-reports")"
( cd "$ROOT/frontend" && bun run lint:correct ) || fail "frontend correct lint failed"
out="$(cd "$ROOT/frontend" && bun test scripts 2>&1)" || { printf "%s\n" "$out" >&2; fail "frontend correct rule proofs failed"; }
require_tests "frontend correct rule proofs" "$(bun_count "$out")"
