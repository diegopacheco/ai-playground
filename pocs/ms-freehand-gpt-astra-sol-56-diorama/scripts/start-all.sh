#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$ROOT/scripts/build-all.sh"
printf '%s\n' 'This is an offline app. Open the link below or run scripts/ui.sh.'
app_url
