#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$ROOT/scripts"
RUN="$ROOT/.run"
LOGS="$RUN/logs"
DB_CONTAINER=pstack-library-postgres
cd "$ROOT"

mkdir -p "$RUN" "$LOGS"

SERVICES="$(grep '=' "$SCRIPTS/ports.env" || true)"

service_names() {
  printf "%s\n" "$SERVICES" | sed '/^$/d' | cut -d= -f1
}

service_port() {
  printf "%s\n" "$SERVICES" | sed '/^$/d' | awk -F= -v n="$1" '$1==n{print $2; exit}'
}

service_url() {
  local port
  port="$(service_port "$1")"
  case "$1" in
    postgres) printf "postgresql://localhost:%s/library\n" "$port" ;;
    *) printf "http://localhost:%s\n" "$port" ;;
  esac
}

export BACKEND_PORT="$(service_port backend)"
export FRONTEND_PORT="$(service_port frontend)"
export POSTGRES_PORT="$(service_port postgres)"

port_pid() {
  lsof -ti "tcp:$1" -sTCP:LISTEN 2>/dev/null | head -1 || true
}

port_up() {
  [ -n "$(port_pid "$1")" ]
}

wait_port_up() {
  local tries
  tries="${2:-60}"
  while [ "$tries" -gt 0 ]; do
    if port_up "$1"; then return 0; fi
    sleep 1
    tries=$((tries - 1))
  done
  return 1
}

wait_port_down() {
  local tries
  tries="${2:-30}"
  while [ "$tries" -gt 0 ]; do
    if ! port_up "$1"; then return 0; fi
    sleep 1
    tries=$((tries - 1))
  done
  return 1
}

db_ready() {
  podman exec "$DB_CONTAINER" pg_isready -U library -d library >/dev/null 2>&1
}

start_db() {
  require podman-compose
  if ! db_ready; then
    podman-compose up -d >"$LOGS/podman-compose.log" 2>&1 || fail "podman-compose up failed, see $LOGS/podman-compose.log"
  fi
  local tries=60
  while [ "$tries" -gt 0 ]; do
    if db_ready; then
      log "postgres up on $(service_url postgres)"
      return 0
    fi
    sleep 1
    tries=$((tries - 1))
  done
  fail "postgres did not become ready on port $POSTGRES_PORT"
}

start_bg() {
  local name dir
  name="$1"
  dir="$2"
  shift 2
  if [ -f "$RUN/$name.pid" ] && kill -0 "$(cat "$RUN/$name.pid")" 2>/dev/null; then
    log "$name already running"
    return 0
  fi
  ( cd "$dir" && exec "$@" >"$LOGS/$name.log" 2>&1 ) &
  echo $! >"$RUN/$name.pid"
  log "$name started pid $!"
}

stop_bg() {
  local name pid port
  name="$1"
  if [ -f "$RUN/$name.pid" ]; then
    pid="$(cat "$RUN/$name.pid")"
    if kill -0 "$pid" 2>/dev/null; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    fi
    rm -f "$RUN/$name.pid"
  fi
  port="$(service_port "$name" || true)"
  if [ -n "$port" ]; then
    wait_port_down "$port" 10 || true
    pid="$(port_pid "$port")"
    if [ -n "$pid" ]; then kill -KILL "$pid" 2>/dev/null || true; fi
  fi
  log "$name stopped"
}

junit_count() {
  local total=0 n
  for n in $(cat "$1"/TEST-*.xml 2>/dev/null | grep -o '<testsuite [^>]*' | sed -nE 's/.* tests="([0-9]+)".*/\1/p'); do
    total=$((total + n))
  done
  printf "%s" "$total"
}

bun_count() {
  printf "%s" "$1" | sed -nE 's/^Ran ([0-9]+) tests?.*/\1/p' | tail -1
}

require_tests() {
  [ "${2:-0}" -gt 0 ] || fail "$1 ran 0 tests"
  log "$1: $2 tests passed"
}

open_url() {
  if command -v open >/dev/null 2>&1; then
    open "$1"
  else
    fail "no browser opener found, open $1 manually"
  fi
}

require() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is required but not installed"
}

log() {
  printf "%s\n" "$*"
}

fail() {
  printf "ERROR: %s\n" "$*" >&2
  exit 1
}
