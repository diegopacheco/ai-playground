#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
for tool in python3 ffmpeg ffprobe npm npx curl lsof; do
  command -v "$tool" >/dev/null || { echo "Install $tool and rerun setup" >&2; exit 1; }
done
npm ci --no-audit --no-fund
npx playwright install chromium
