#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
output=$(mktemp ./index.html.XXXXXX)
trap 'rm -f "$output"' EXIT
cat > "$output" <<'HTML'
<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Night Block</title>
<style>
html { background: #080d15; }
body { margin: 0; }
img { display: block; width: 100%; height: 100vh; height: 100dvh; object-fit: contain; }
</style>
<main><img alt="Moonlit brick apartments and rain-slick streets above a cutaway subway platform with waiting passengers and a silver train."
HTML
printf 'src="data:image/png;base64,' >> "$output"
base64 < night-block.png | tr -d '\n' >> "$output"
printf '"></main>\n</html>\n' >> "$output"
chmod 644 "$output"
mv "$output" index.html
