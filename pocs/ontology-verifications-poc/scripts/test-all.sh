#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

"$SCRIPTS/lint.sh"
"$SCRIPTS/cli.sh" scenarios
"$SCRIPTS/unit-test.sh"
"$SCRIPTS/integration-test.sh"
"$SCRIPTS/e2e-test.sh"
log "all tests passed"
