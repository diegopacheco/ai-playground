#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if ! is_up "$APP"; then echo "app is DOWN, run scripts/start-all.sh first" >&2; exit 1; fi
BASE="$(service_url "$APP")/api"

call() {
  curl -sf -X POST -H 'Content-Type: application/json' -d "$2" "$BASE$1"
}

expect() {
  if ! echo "$1" | grep -q "$2"; then echo "FAIL $3: $1" >&2; exit 1; fi
  echo "PASS $3"
}

chat="$(call /chat '{"message":"Reply with the single word: pong"}')"
expect "$chat" '"answer":"[^"]*[Pp]ong' "chat answers through claude -p"

rebook="$(call /rebook '{"message":"AF1234 to Montreal is cancelled, I must land before midnight"}')"
expect "$rebook" '"best":{"mode":"PARTNERS","carrier":"Air Canada"' "rebook picks the earliest arrival before midnight"

draft="$(call /haiku '{"topic":"spring"}')"
expect "$draft" '"haiku":"' "haiku drafted and waiting for approval"
session="$(echo "$draft" | sed -E 's/.*"sessionId":"([^"]+)".*/\1/')"
run="$(echo "$draft" | sed -E 's/.*"runId":"([^"]+)".*/\1/')"
review="$(call "/haiku/$session/$run/review" '{"approved":true,"comment":"lovely"}')"
expect "$review" '"approved":true,"comment":"lovely"' "haiku run resumed from its checkpoint"
