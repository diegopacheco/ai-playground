#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

BLENDER="$(find_blender)"
[ -n "$BLENDER" ] || fail "blender is required to rebuild the models"
mkdir -p "$ROOT/public/models" "$ROOT/public/textures" "$ROOT/public/samples"
"$BLENDER" -b --factory-startup --python "$ROOT/art/scene.py" -- "$ROOT/public" all >"$LOGS/blender-scene.log" 2>&1 || fail "blender scene export failed, see $LOGS/blender-scene.log"
"$BLENDER" -b --factory-startup --python "$ROOT/art/sample.py" -- "$ROOT/public/samples" >"$LOGS/blender-sample.log" 2>&1 || fail "blender sample render failed, see $LOGS/blender-sample.log"
count="$(cat "$LOGS/blender-scene.log" "$LOGS/blender-sample.log" | grep -c '^exported\|^rendered' || true)"
[ "$count" -gt 0 ] || fail "blender produced 0 assets"
log "blender produced $count assets in public/"
