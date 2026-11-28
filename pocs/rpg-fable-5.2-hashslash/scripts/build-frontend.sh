#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "frontend build started"

blender="$(find_blender)"
if [ -n "$blender" ]; then
  log "exporting models with $("$blender" --version | head -1)"
  "$blender" -b --factory-startup -P "$ROOT/tools/build_models.py" -- "$ROOT/assets/models" >"$LOGS/blender.log" 2>&1 \
    || fail "blender export failed, see $LOGS/blender.log"
else
  log "blender not found, keeping the committed models"
fi

count=0
for model in "$ROOT"/assets/models/*.glb; do
  [ -s "$model" ] || fail "model $model is missing or empty"
  count=$((count + 1))
done

for f in "$ROOT"/js/*.js; do
  node --check "$f" || fail "syntax error in $f"
done

log "frontend build done, $count models ready"
