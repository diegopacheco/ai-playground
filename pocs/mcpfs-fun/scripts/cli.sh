#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
container_running || "$SCRIPTS/start-all.sh" >/dev/null
[ "$#" -gt 0 ] || fail "usage: ./scripts/cli.sh COMMAND [ARG...], for instance ./scripts/cli.sh ls $MOUNT"
if [ "$1" = "--help" ]; then
  log "runs a command inside the mcpfs container, for instance ./scripts/cli.sh $MOUNT/tools/add --a 2 --b 40"
  exit 0
fi
podman exec "$CONTAINER" "$@"
