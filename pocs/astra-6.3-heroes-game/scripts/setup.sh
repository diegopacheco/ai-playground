#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
npm ci --prefer-offline --no-audit --no-fund
if [ ! -x "$(node -p 'require("playwright").chromium.executablePath()')" ]; then npx playwright install chromium; fi
