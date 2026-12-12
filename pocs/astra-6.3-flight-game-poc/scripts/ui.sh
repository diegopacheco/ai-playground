#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
running || fail "Run scripts/start-all.sh first"
service_url
npx playwright screenshot --browser chromium --wait-for-selector "#fly:enabled" "$(service_url)" .run/hangar.png
echo "Saved .run/hangar.png"
