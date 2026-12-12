#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if ! running; then
  ./scripts/start-all.sh
  trap './scripts/stop-all.sh' EXIT
fi
npx playwright test
