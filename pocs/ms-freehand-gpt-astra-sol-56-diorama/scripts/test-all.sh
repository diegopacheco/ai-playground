#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$ROOT/scripts/unit-test.sh"
"$ROOT/scripts/e2e-test.sh"
