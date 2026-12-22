#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require jq

gate() {
  local name lines branches
  name="$1"
  lines="$2"
  branches="$3"
  log "$name lines $lines% branches $branches%"
  awk -v l="$lines" -v b="$branches" 'BEGIN { exit !(l >= 80 && b >= 70) }' || fail "$name is under 80% lines or 70% branches"
}

cd "$ROOT/backend"
uv run pytest --cov --cov-branch --cov-report= -q || fail "backend tests failed"
uv run coverage json -q -o "$RUN/backend-coverage.json"
gate backend \
  "$(jq -r '.totals | 100 * .covered_lines / .num_statements | floor' "$RUN/backend-coverage.json")" \
  "$(jq -r '.totals | 100 * .covered_branches / .num_branches | floor' "$RUN/backend-coverage.json")"

cd "$ROOT/frontend"
bunx vitest run --coverage || fail "frontend coverage failed"
gate frontend \
  "$(jq -r '.total.lines.pct' coverage/coverage-summary.json)" \
  "$(jq -r '.total.branches.pct' coverage/coverage-summary.json)"
