#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

"$SCRIPTS/unit-test.sh"
"$SCRIPTS/e2e-test.sh"
log "all test suites passed"
