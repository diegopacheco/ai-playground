#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require podman
podman container exists "$RATTLE_CONTAINER" || fail "no $RATTLE_CONTAINER container, run ./scripts/rattle-bootstrap.sh"
podman exec "$RATTLE_CONTAINER" test -x /src/rattle/rattle/build/rattle || fail "the rattle compiler is not built yet, see ./scripts/status.sh"
podman exec "$RATTLE_CONTAINER" rm -rf /src/elevator
podman cp "$ROOT/rattle/elevator" "$RATTLE_CONTAINER:/src/elevator"
set +e
output="$(podman exec -w /src/elevator "$RATTLE_CONTAINER" bazel build //:elevator 2>&1)"
code=$?
set -e
printf "%s\n" "$output" | tail -60
printf '{"exitCode": %s, "checkedAt": "%s", "output": %s}\n' "$code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(printf "%s" "$output" | tail -80 | bun -e 'process.stdout.write(JSON.stringify(await Bun.stdin.text()))')" >"$RUN/rattle-result.json"
[ "$code" -eq 0 ] || fail "rattle refused the elevator crate, exit $code"
log "rattle proved the elevator crate"
