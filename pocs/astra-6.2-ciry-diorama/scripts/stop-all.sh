#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/viewer-process.sh"
if ! pid=$(viewer_pid); then
    echo "Night Block is closed."
    exit 0
fi
kill -TERM "$pid"
for ((i=0; i<15; i++)); do
    if ! viewer_pid >/dev/null; then
        echo "Night Block closed."
        exit 0
    fi
    sleep 1
done
echo "Night Block is still running." >&2
exit 1
