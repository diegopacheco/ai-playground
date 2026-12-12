#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if available; then
  echo "frontend $(service_url) UP pid $pid"
else
  echo "frontend $(cat .run/port 2>/dev/null || echo "$frontend") DOWN pid -"
fi
