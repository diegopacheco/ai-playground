#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
output=$(mktemp ./index.html.XXXXXX)
trap 'rm -f "$output"' EXIT
cat scene/view.html > "$output"
printf 'src="data:image/png;base64,' >> "$output"
base64 < night-block.png | tr -d '\n' >> "$output"
printf '">\n' >> "$output"
cat scene/controls.html >> "$output"
printf '<script>\n' >> "$output"
cat scene/model.js scene/camera.js >> "$output"
printf '</script>\n</html>\n' >> "$output"
chmod 644 "$output"
mv "$output" index.html
