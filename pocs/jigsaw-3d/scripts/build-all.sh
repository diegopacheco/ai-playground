#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

if [ -n "$(find_blender)" ] && [ "${SKIP_BLENDER:-0}" != "1" ]; then
  "$SCRIPTS/build-models.sh"
else
  log "skipping blender, keeping the committed assets"
fi
"$SCRIPTS/build-frontend.sh"
