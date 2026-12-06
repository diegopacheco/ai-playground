#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
pid="$(port_pid "$APP")"
if [ -n "$pid" ]; then
  echo "app port=$APP UP pid=$pid"
else
  echo "app port=$APP DOWN"
fi
