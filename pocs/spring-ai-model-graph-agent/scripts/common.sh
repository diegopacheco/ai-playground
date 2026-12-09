#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT/.run"
LOG_DIR="$RUN_DIR/logs"
source "$ROOT/scripts/ports.env"

JAR="$ROOT/target/spring-ai-model-graph-agent-1.0.0.jar"

use_java() {
  if [ -d "$HOME/.sdkman/candidates/java" ] && [ -z "${JAVA_HOME:-}" ]; then
    local jdk
    jdk="$(ls -d "$HOME"/.sdkman/candidates/java/25* 2>/dev/null | tail -1 || true)"
    if [ -n "$jdk" ]; then export JAVA_HOME="$jdk"; export PATH="$JAVA_HOME/bin:$PATH"; fi
  fi
}

port_pid() {
  lsof -ti "tcp:$1" -sTCP:LISTEN 2>/dev/null | head -1 || true
}

is_up() {
  [ -n "$(port_pid "$1")" ]
}

wait_for_port() {
  local port="$1" tries=60
  while [ "$tries" -gt 0 ]; do
    if is_up "$port"; then return 0; fi
    sleep 1
    tries=$((tries - 1))
  done
  echo "port $port did not open in 60 seconds" >&2
  return 1
}

service_url() {
  echo "http://localhost:$1"
}
