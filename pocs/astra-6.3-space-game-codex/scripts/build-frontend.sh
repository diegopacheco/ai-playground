#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
mkdir -p .run/site
cp -R index.html assets .run/site/
echo "Static build ready in .run/site"
