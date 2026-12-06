#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/viewer-process.sh"
if viewer_pid >/dev/null; then
    echo "Night Block is already open."
    exit 0
fi
mkdir -p "$profile"
url=$(node -p 'require("node:url").pathToFileURL(process.argv[1]).href' "$ROOT/index.html")
exec npx playwright open --browser chromium --user-data-dir "$profile" "$url"
