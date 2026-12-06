#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
use_java
cd "$ROOT"
for tool in java mvn claude; do
  if ! command -v "$tool" >/dev/null 2>&1; then echo "missing $tool on PATH" >&2; exit 1; fi
done
mkdir -p "$LOG_DIR"
mvn -q -B dependency:go-offline
echo "setup done"
