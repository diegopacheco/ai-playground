#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [ -n "$(find_blender)" ]; then
  "$SCRIPTS/build-models.sh"
else
  log "blender not found, keeping the committed models"
fi
"$SCRIPTS/build-frontend.sh"
