#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
"$ROOT/scripts/unit-test.sh"
"$ROOT/scripts/integration-test.sh"
if is_up "$APP"; then
  "$ROOT/scripts/e2e-test.sh"
else
  echo "e2e skipped: app is DOWN, run scripts/start-all.sh then scripts/e2e-test.sh"
fi
