#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

PSTACK_REF=ecaecf2a4bcdf75d2e0ebfcd3a20dcdbcb2320a8
BASE="https://raw.githubusercontent.com/cursor/plugins/$PSTACK_REF/pstack/skills"
DEST="$ROOT/.claude/skills"
FILES="correct/SKILL.md
create-verification-skill/SKILL.md
create-verification-skill/references/feature-map-example/README.md
create-verification-skill/references/feature-map-example/create-note.md
create-verification-skill/references/feature-map-example/search.md"

require curl
for f in $FILES; do
  mkdir -p "$(dirname "$DEST/$f")"
  curl -fsSL "$BASE/$f" -o "$DEST/$f" || fail "could not download $f"
done
log "pstack skills correct and create-verification-skill installed in $DEST at $PSTACK_REF"
