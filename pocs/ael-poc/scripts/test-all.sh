#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

"$SCRIPTS/unit-test.sh"
"$SCRIPTS/integration-test.sh"
"$SCRIPTS/arch-test.sh"
log "all tests passed"
