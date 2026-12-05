#!/usr/bin/env bash
set -euo pipefail
M=/mnt/mcp
pass=0
check() {
  local name expected actual
  name="$1"; expected="$2"; actual="$3"
  if [[ "$actual" != *"$expected"* ]]; then
    printf 'FAIL %s\n  expected to contain: %s\n  actual: %s\n' "$name" "$expected" "$actual" >&2
    exit 1
  fi
  pass=$((pass + 1))
  printf 'PASS %s\n' "$name"
}
check "root has tools resources skills search" "resources search skills tools" "$(ls "$M" | tr '\n' ' ')"
check "tools are files" "add shout word_count" "$(ls "$M/tools" | tr '\n' ' ')"
check "resource readable with cat" "This note came from a Python MCP server." "$(cat "$M/resources/notes/fun/hello.md")"
check "skill readable with cat" "name: haiku" "$(cat "$M/skills/fun/haiku/SKILL.md")"
check "skill reference file" "directory: 4" "$(cat "$M/skills/fun/haiku/references/syllables.md")"
check "search finds tool by description" "tools/word_count" "$("$M/search" --tools 'count the words')"
check "tool help shows schema" "Add two integers" "$("$M/tools/add" --help)"
check "tool named options" '{"sum":42}' "$("$M/tools/add" --a 2 --b 40)"
check "tool json stdin" '{"chars":15,"words":3}' "$(printf '%s' '{"text":"files are tools"}' | "$M/tools/word_count")"
check "tool json argument" '{"text":"MOUNT!"}' "$("$M/tools/shout" '{"text":"mount"}')"
check "xattr keeps original uri" "notes://fun/mcpfs.md" "$(getfattr --only-values -n user.mcp.uri "$M/resources/notes/fun/mcpfs.md")"
if "$M/tools/add" '{"a":"2","b":1}' >/dev/null 2>&1; then
  printf 'FAIL bad input must exit nonzero\n' >&2
  exit 1
fi
pass=$((pass + 1))
printf 'PASS bad input exits nonzero\n'
printf '%s checks passed\n' "$pass"
