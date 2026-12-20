#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[ -x "$ANTT_BIN" ] || fail "AnTT is not built, run ./scripts/setup.sh"
out="$(cd "$ROOT/antt" && "$ANTT_BIN" check src 2>&1)" || { printf "%s\n" "$out"; fail "AnTT refused the elevator proofs"; }
admitted="$(printf "%s\n" "$out" | sed -n 's/.*library .elevator.: .*, \([0-9]*\) declaration(s) admitted, \([0-9]*\) not.*/\1 \2/p' | head -1)"
ok="${admitted%% *}"
bad="${admitted##* }"
[ "${ok:-0}" -gt 0 ] || fail "AnTT admitted no declarations"
[ "${bad:-1}" -eq 0 ] || fail "AnTT left $bad declarations not admitted"
log "proofs checked: $ok declarations admitted, 0 refused, no holes"
