#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

require_setup
build_if_stale

XDG_DATA_HOME="$(mktemp -d)"
export XDG_DATA_HOME
trap 'rm -rf "$XDG_DATA_HOME"' EXIT
REPLIES="$XDG_DATA_HOME/replies.jsonl"

title() {
  printf "\n== %s\n" "$*"
}

print_command() {
  local arg
  printf "\n$ snip"
  for arg in "$@"; do
    case "$arg" in
      *[!a-zA-Z0-9=._/-]*) printf " '%s'" "$arg" ;;
      *) printf " %s" "$arg" ;;
    esac
  done
  printf "\n"
}

snip() {
  local expected="$1" status=0
  shift
  print_command "$@"
  node "$LAUNCHER" "$@" </dev/null 2>&1 || status=$?
  [ "$status" -eq "$expected" ] || fail "snip $1 exited with $status, expected $expected"
  [ "$status" -eq 0 ] || log "(exit $status)"
}

wait_for_fill() {
  local tries=10
  while [ "$tries" -gt 0 ]; do
    if grep -q '"id":2' "$REPLIES"; then return 0; fi
    sleep 1
    tries=$((tries - 1))
  done
  fail "the MCP server did not answer"
}

agent_requests() {
  printf '%s\n' \
    '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"run","version":"1.0.0"}}}' \
    '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
    '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' \
    '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"fill","arguments":{"name":"restart","set":["app=api","ns=prod"]}}}'
  wait_for_fill
}

title "1/6 Save commands with placeholders"
snip 0 add restart 'kubectl rollout restart deploy/{{app}} -n {{ns}}' -t k8s -d 'Restart a deployment'
snip 0 add logs 'kubectl logs -f deploy/{{app}} -n {{ns}}' -t k8s -d 'Follow the logs'
snip 0 add undo 'git reset --soft HEAD~{{count}}' -t git -d 'Undo commits, keep changes'

title "2/6 Find them"
snip 0 list
snip 0 list --tag git --json

title "3/6 Fill one in"
snip 0 fill restart --set app=api --set ns=prod

title "4/6 Mistakes are caught"
snip 1 fill restart --set app=api
snip 1 add restart ls
snip 2 lsit

title "5/6 An AI agent uses the same commands over MCP"
print_command mcp
: >"$REPLIES"
agent_requests | node "$LAUNCHER" mcp >"$REPLIES"
bun -e '
  const replies = (await Bun.stdin.text()).trim().split("\n").map((line) => JSON.parse(line));
  const result = (id) => replies.find((reply) => reply.id === id).result;
  console.log("agent sees tools:", result(1).tools.map((tool) => tool.name).join(", "));
  console.log("agent calls fill:", result(2).structuredContent.command);
' <"$REPLIES"

title "6/6 Delete needs a yes"
snip 1 rm undo
snip 0 rm undo --yes
snip 0 list

log ""
log "run done, your own snippets were not touched"
