#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require bun
bun install
if [ -z "$(find_blender)" ]; then
  log "blender not found: the committed models in public/models are used, build-models.sh will not run"
fi
log "setup done"
