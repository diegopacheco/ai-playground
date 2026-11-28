#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

log "setup started"

require python3
require node

for f in vendor/three.module.js vendor/three.core.js vendor/loaders/GLTFLoader.js assets/models/hero.glb; do
  [ -f "$ROOT/$f" ] || fail "$f is missing"
done

if [ -z "$(find_blender)" ]; then
  log "blender not found, the committed models in assets/models are used as they are"
fi

touch "$ROOT/.gitignore"
if ! grep -q '^\.run/$' "$ROOT/.gitignore"; then
  printf ".run/\n" >>"$ROOT/.gitignore"
fi

log "setup done"
