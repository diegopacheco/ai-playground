#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require podman

step=0
total=9

title() {
  step=$((step + 1))
  printf '\n[%s/%s] %s\n' "$step" "$total" "$1"
  printf '%s\n' "$2"
}

run() {
  printf '\n$ %s\n' "$1"
  podman exec "$CONTAINER" bash -c "$1" || printf '(exit %s)\n' "$?"
}

"$SCRIPTS/start-all.sh" >/dev/null
log "mcpfs-fun: a Python MCP server mounted as files at $CONTAINER:$MOUNT"
log "Nothing below speaks JSON-RPC. Only ls, cat, find and plain commands."

title "The MCP server becomes a directory tree" "mcpfs called initialize, resources/list, skills/list and tools/list, then built these files."
run "find $MOUNT | sort"

title "An MCP resource is a file you cat" "cat sends resources/read for notes://fun/hello.md."
run "cat $MOUNT/resources/notes/fun/hello.md"

title "An MCP skill is a folder with SKILL.md" "Any agent that reads files can load this skill. No MCP client needed."
run "cat $MOUNT/skills/fun/haiku/SKILL.md"
run "cat $MOUNT/skills/fun/haiku/references/syllables.md"

title "An MCP tool is a script with --help" "The help text comes from the tool input schema."
run "$MOUNT/tools/add --help"

title "Call a tool 3 ways" "Named options, a JSON argument and JSON on stdin all become tools/call."
run "$MOUNT/tools/add --a 2 --b 40"
run "$MOUNT/tools/shout '{\"text\":\"mount\"}'"
run "printf '%s' '{\"text\":\"files are tools\"}' | $MOUNT/tools/word_count"

title "Compose MCP with the shell" "Resources feed tools through cat, head and a for loop."
run "$MOUNT/tools/word_count --text \"\$(cat $MOUNT/resources/notes/fun/mcpfs.md)\""
run "$MOUNT/tools/shout --text \"\$(head -1 $MOUNT/resources/notes/fun/hello.md)\""
run "for f in $MOUNT/resources/notes/fun/*.md; do printf '%s ' \"\$(basename \$f)\"; $MOUNT/tools/word_count --text \"\$(cat \$f)\"; done"

title "Find a tool by what it does" "search reads the tool descriptions, so you do not need to know the name."
run "$MOUNT/search --tools 'count the words'"
run "$MOUNT/search haiku"

title "Bad input fails like any Unix command" "A string for an integer gives a non-zero exit, so set -e scripts stop."
run "$MOUNT/tools/add '{\"a\":\"2\",\"b\":1}'; echo \"exit code: \$?\""

title "The original MCP URI stays on the file" "Each file keeps the URI the server sent, as an xattr."
run "getfattr --absolute-names -n user.mcp.uri $MOUNT/resources/notes/fun/mcpfs.md"

printf '\nDone: %s/%s steps. Run ./scripts/cli.sh COMMAND to try your own.\n' "$step" "$total"
