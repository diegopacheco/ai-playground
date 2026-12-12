#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
npm run build
perl -pi -e 's/[ \t]+$//; s/^ +(?=\t)//' dist/assets/*.js
