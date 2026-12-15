#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

BLENDER="$(find_blender)"
[ -n "$BLENDER" ] || fail "blender is required to rebuild the models"
"$BLENDER" -b --factory-startup --python "$ROOT/art/models.py" -- "$ROOT/public/models" >"$LOGS/blender.log" 2>&1 || fail "blender export failed, see $LOGS/blender.log"
count="$(grep -c '^exported' "$LOGS/blender.log" || true)"
[ "$count" -gt 0 ] || fail "blender exported 0 models, see $LOGS/blender.log"
log "exported $count models to public/models"
