#!/usr/bin/env bash
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$ROOT"
require uv "install it from https://docs.astral.sh/uv/"
require git "install git"
require claude "install Claude Code and sign in, the reviewer runs claude -p"
mkdir -p "$LOG_DIR"
uv sync
if ! command -v freehand >/dev/null 2>&1; then
  uv tool install --python 3.12 freehand-ai
fi
freehand --version
signin="$(freehand status || true)"
if echo "$signin" | grep "Not signed in with ChatGPT" >/dev/null; then
  echo "freehand is not signed in. Run: freehand login" >&2
fi
