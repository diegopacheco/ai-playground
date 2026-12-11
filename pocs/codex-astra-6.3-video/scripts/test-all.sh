#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ffmpeg -hide_banner -loglevel error -xerror -i site/media/porto-alegre.webm -f null -
scripts/ui-test.sh
