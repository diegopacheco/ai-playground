#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
test -f index.html
printf '%s\n' 'Offline frontend: READY. No service, port or background process.'
app_url
