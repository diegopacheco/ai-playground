#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
port="$(service_port app)"
port_up "$port" || fail "app is not running on $port, run ./scripts/start-all.sh first"
uv run python e2e/live_run.py "$(service_url app)"
