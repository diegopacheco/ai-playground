#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_setup
build_if_stale
bun test tests/e2e || fail "e2e tests failed"
