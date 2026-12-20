#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

down=0
printf "%-14s %-8s %-6s %s\n" SERVICE PORT STATE PID
for name in $(service_names); do
  port="$(service_port "$name")"
  pid="$(port_pid "$port")"
  if [ -n "$pid" ]; then
    printf "%-14s %-8s %-6s %s\n" "$name" "$port" UP "$pid"
  else
    printf "%-14s %-8s %-6s %s\n" "$name" "$port" DOWN "-"
    down=$((down + 1))
  fi
done

if podman container exists "$RATTLE_CONTAINER" 2>/dev/null; then
  if podman exec "$RATTLE_CONTAINER" test -x /src/rattle/rattle/build/rattle 2>/dev/null; then
    printf "%-14s %s\n" rattle "compiler ready"
  elif podman exec "$RATTLE_CONTAINER" test -f /src/bootstrap.exit 2>/dev/null; then
    printf "%-14s %s\n" rattle "bootstrap exited $(podman exec "$RATTLE_CONTAINER" cat /src/bootstrap.exit)"
  else
    printf "%-14s %s\n" rattle "bootstrapping"
  fi
else
  printf "%-14s %s\n" rattle "not started, run ./scripts/rattle-bootstrap.sh"
fi

exit "$down"
