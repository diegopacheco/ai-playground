#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
for file in src/*.js; do node --check "$file"; done
node --input-type=module -e 'import {access} from "node:fs/promises"; for (const file of ["index.html", "src/style.css", "src/world.js", "src/renderer.js", "src/app.js", "assets/logo.svg"]) await access(file)'
printf '%s\n' 'Frontend checked. The offline app is ready.'
