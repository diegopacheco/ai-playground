#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 - <<'PY'
from pathlib import Path
from base64 import b64decode
from html.parser import HTMLParser

class Viewer(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "img":
            images.append(dict(attrs))

images = []
Viewer().feed(Path("index.html").read_text())
assert len(images) == 1 and images[0]["alt"]
prefix, data = images[0]["src"].split(",", 1)
assert prefix == "data:image/png;base64"
assert b64decode(data, validate=True) == Path("night-block.png").read_bytes()
print("Offline viewer embeds the full original PNG and supplies a text description.")
PY
