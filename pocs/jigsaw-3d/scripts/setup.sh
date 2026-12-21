#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
bun install
if [ -z "$(find_blender)" ]; then
  log "blender not found: the committed models, textures and sample pictures in public/ are used"
fi
log "setup done"
