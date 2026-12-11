#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_ael

log "1/5 spec matches the code"
"$AEL" check --strict --depth --no-daemon || fail "ael check failed on the real code"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

fresh_copy() {
  rm -rf "$WORK/app"
  mkdir -p "$WORK/app"
  tar --exclude node_modules --exclude .run --exclude .git -cf - . | tar -xf - -C "$WORK/app"
}

expect_rule() {
  local name rule out
  name="$1"
  rule="$2"
  if out="$("$AEL" check --strict --no-daemon --root "$WORK/app" 2>&1)"; then
    fail "$name: ael check passed but must fail with $rule"
  fi
  printf "%s\n" "$out" | grep -q "$rule" || fail "$name: expected $rule, got: $out"
  log "   caught: $(printf "%s\n" "$out" | grep -m1 "$rule" | sed 's/^ *//')"
}

log "2/5 HTTP handler imports the seat store directly"
fresh_copy
printf "import { createStore } from './store.js';\n" >> "$WORK/app/backend/src/server.js"
expect_rule "api imports store" "arch/forbidden-dep"

log "3/5 browser code imports the booking engine"
fresh_copy
printf "import { Booking } from '../backend/src/booking.js';\n" >> "$WORK/app/frontend/app.js"
expect_rule "ui imports booking" "arch/forbidden-dep"

log "4/5 the double-sell test gets weakened"
fresh_copy
sed -i.bak "s/assert.equal(booking.listOrders().filter((o) => o.seats.includes('A1')).length, 1);/assert.ok(true);/" "$WORK/app/backend/test/booking.test.js"
rm -f "$WORK/app/backend/test/booking.test.js.bak"
expect_rule "verifier weakened" "drift/verifier-modified"

log "5/5 the hold operation is renamed"
fresh_copy
sed -i.bak "s/holdSeats(seatIds, customer) {/reserve(seatIds, customer) {/" "$WORK/app/backend/src/booking.js"
rm -f "$WORK/app/backend/src/booking.js.bak"
expect_rule "hold renamed" "bind/broken-anchor"

log "arch tests passed"
