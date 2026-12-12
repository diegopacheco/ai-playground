#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
available || { echo "Start Astra first" >&2; exit 1; }
npx playwright screenshot --wait-for-timeout=600 "$(service_url)" .run/ui.png
echo "Viewport saved to .run/ui.png"
