#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require uv
uv sync
engine="${ENGINE:-omp}"
case "$engine" in
  omp)
    command -v omp >/dev/null 2>&1 || fail "omp is not installed: run 'brew install can1357/tap/omp', then 'omp' and '/login' with your Anthropic subscription"
    omp --version >/dev/null || fail "omp is installed but not working"
    ;;
  claude)
    require claude
    claude --version >/dev/null || fail "claude CLI is not working, run claude once and log in with your subscription"
    ;;
  *)
    fail "ENGINE must be omp or claude, got $engine"
    ;;
esac
log "setup done for engine $engine"
