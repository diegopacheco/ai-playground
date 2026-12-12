#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if ! available; then
  scripts/start-all.sh
  trap 'scripts/stop-all.sh' EXIT
fi
ASTRA_URL="$(service_url)" npx playwright test tests --reporter=list
