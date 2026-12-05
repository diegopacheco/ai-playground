#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require uv
(cd "$SERVER" && uv run python -m unittest discover -s tests -v && uv run ty check)
