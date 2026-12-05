#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$ROOT/scripts"
SERVER="$ROOT/server"
IMAGE="mcpfs-fun:latest"
CONTAINER="mcpfs-fun"
MOUNT="/mnt/mcp"
cd "$ROOT"

log() {
  printf "%s\n" "$*"
}

fail() {
  printf "ERROR: %s\n" "$*" >&2
  exit 1
}

require() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is required but not installed"
}

container_running() {
  [ "$(podman inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" = "true" ]
}

mount_ready() {
  podman exec "$CONTAINER" test -e "$MOUNT/tools" 2>/dev/null
}

wait_mount_ready() {
  local tries
  tries=30
  while [ "$tries" -gt 0 ]; do
    if mount_ready; then return 0; fi
    container_running || return 1
    sleep 1
    tries=$((tries - 1))
  done
  return 1
}
