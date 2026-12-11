#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
PLAYER_URL="$URL" npx playwright test --workers=1 --output=.run/test-results
