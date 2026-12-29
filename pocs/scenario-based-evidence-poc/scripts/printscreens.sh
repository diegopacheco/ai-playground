#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

port_up "$(service_port frontend)" || fail "frontend is not running, run ./scripts/start-all.sh first"
mkdir -p printscreens
NOTES_URL="$(service_url frontend)" bun e2e/printscreens.ts
bun evidence/printscreens.ts
