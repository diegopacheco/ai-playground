#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

db_ready || fail "postgres is not running, run ./scripts/start-all.sh first"
podman exec -it "$DB_CONTAINER" psql -U library -d library "$@"
