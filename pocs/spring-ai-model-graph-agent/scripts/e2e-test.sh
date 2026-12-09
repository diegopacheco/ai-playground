#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if ! is_up "$APP"; then echo "app is DOWN, run scripts/start-all.sh first" >&2; exit 1; fi
BASE="$(service_url "$APP")/api/taglines"

call() {
  curl -sf -X POST -H 'Content-Type: application/json' -d "$2" "$BASE$1"
}

expect() {
  if ! echo "$1" | grep -q "$2"; then echo "FAIL $3: $1" >&2; exit 1; fi
  echo "PASS $3"
}

draft="$(call "" '{"product":"Lumen desk lamp","audience":"developers who code at night"}')"
echo "$draft"
expect "$draft" '"tagline":"[^"]\{3,\}"' "claude -p drafted a tagline and the run paused for approval"
session="$(echo "$draft" | sed -E 's/.*"sessionId":"([^"]+)".*/\1/')"
run="$(echo "$draft" | sed -E 's/.*"runId":"([^"]+)".*/\1/')"
decision="$(call "/$session/$run/decision" '{"approved":true,"comment":"ship it"}')"
echo "$decision"
expect "$decision" '"approved":true,"comment":"ship it"' "approval resumed the run from its file checkpoint"
