#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require mvn
start_db
rm -rf "$ROOT/backend/target/failsafe-reports"
( cd "$ROOT/backend" && mvn -B -q test-compile failsafe:integration-test failsafe:verify ) || fail "integration tests failed"
require_tests "backend integration" "$(junit_count "$ROOT/backend/target/failsafe-reports")"
