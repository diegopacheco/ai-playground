#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

port_up "$(service_port frontend)" || fail "frontend is not running, run ./scripts/start-all.sh first"
open_url "$(service_url frontend)"
