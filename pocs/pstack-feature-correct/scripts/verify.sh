#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

API="$(service_url backend)/api"
RUN_ID="verify-$(date +%Y%m%d%H%M%S)"
SEED="$(date +%s)"
SEED="${SEED: -8}"
STEPS=""
PASSED=0
FAILED=0
TOTAL_FAILED=0
LAST_BODY=""

json_escape() {
  printf "%s" "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | tr -d '\n\r'
}

isbn13() {
  local p sum i d
  p="$1"
  sum=0
  for i in 0 1 2 3 4 5 6 7 8 9 10 11; do
    d="${p:$i:1}"
    if [ $((i % 2)) -eq 0 ]; then sum=$((sum + d)); else sum=$((sum + d * 3)); fi
  done
  printf "%s%s" "$p" $(((10 - sum % 10) % 10))
}

call() {
  local step method path body expected contains status ok
  step="$1"; method="$2"; path="$3"; body="$4"; expected="$5"; contains="${6:-}"
  if [ "$method" = GET ]; then
    status="$(curl -s -o "$RUN/verify-body" -w '%{http_code}' -H "X-Correlation-Id: $RUN_ID" "$API$path")"
  else
    status="$(curl -s -o "$RUN/verify-body" -w '%{http_code}' -X "$method" -H "Content-Type: application/json" -H "X-Correlation-Id: $RUN_ID" -d "$body" "$API$path")"
  fi
  LAST_BODY="$(cat "$RUN/verify-body")"
  ok=false
  if [ "$status" = "$expected" ] && { [ -z "$contains" ] || printf "%s" "$LAST_BODY" | grep -qF -- "$contains"; }; then
    ok=true
    PASSED=$((PASSED + 1))
  else
    FAILED=$((FAILED + 1))
  fi
  if [ -n "$STEPS" ]; then STEPS="$STEPS,"; fi
  STEPS="$STEPS{\"step\":\"$step\",\"request\":\"$method /api$path\",\"requestBody\":\"$(json_escape "$body")\",\"expected\":$expected,\"status\":$status,\"ok\":$ok,\"response\":\"$(json_escape "$LAST_BODY")\"}"
  printf "%-26s %-5s %-24s expected %s got %s %s\n" "$step" "$method" "/api$path" "$expected" "$status" "$([ "$ok" = true ] && echo PASS || echo FAIL)"
}

id_of() {
  printf "%s" "$LAST_BODY" | sed -nE 's/.*"id":([0-9]+).*/\1/p' | head -1
}

begin() {
  STEPS=""
  PASSED=0
  FAILED=0
  log "== $1 ($RUN_ID)"
}

finish() {
  mkdir -p "$ROOT/artifacts/$1"
  printf '{"feature":"%s","runId":"%s","entryPoint":"REST API through scripts/verify.sh","passed":%s,"failed":%s,"steps":[%s]}\n' \
    "$1" "$RUN_ID" "$PASSED" "$FAILED" "$STEPS" >"$ROOT/artifacts/$1/evidence.json"
  log "$1: $PASSED passed, $FAILED failed, evidence in artifacts/$1/evidence.json"
  TOTAL_FAILED=$((TOTAL_FAILED + FAILED))
}

doctor() {
  local problems=0 header pid
  db_ready && log "postgres ready on $(service_url postgres)" || { log "postgres not ready"; problems=$((problems + 1)); }
  pid="$(port_pid "$BACKEND_PORT")"
  if [ -z "$pid" ]; then
    log "backend not listening on $BACKEND_PORT"
    problems=$((problems + 1))
  else
    if [ -f "$RUN/backend.pid" ] && [ "$(cat "$RUN/backend.pid")" = "$pid" ]; then
      log "backend pid $pid was started by scripts/start-all.sh"
    else
      log "backend on $BACKEND_PORT was not started by scripts/start-all.sh, refusing to drive it"
      problems=$((problems + 1))
    fi
    header="$(curl -s -D - -o /dev/null -H "X-Correlation-Id: doctor-$RUN_ID" "$API/books" | tr -d '\r' | grep -i '^x-correlation-id:' || true)"
    if printf "%s" "$header" | grep -q "doctor-$RUN_ID"; then log "backend answers $API/books and echoes the correlation id"; else log "backend does not echo X-Correlation-Id"; problems=$((problems + 1)); fi
  fi
  port_up "$FRONTEND_PORT" && log "frontend up on $(service_url frontend)" || { log "frontend not listening on $FRONTEND_PORT"; problems=$((problems + 1)); }
  [ "$problems" -eq 0 ] || fail "doctor found $problems problems"
  log "doctor ok"
}

books() {
  local isbn bad id
  begin books
  isbn="$(isbn13 "979${SEED}1")"
  bad="${isbn:0:12}$(( (${isbn:12:1} + 1) % 10 ))"
  call books-add POST /books "{\"isbn\":\"$isbn\",\"title\":\"Verify $RUN_ID\",\"author\":\"pstack\"}" 201 "\"isbn\":\"$isbn\""
  id="$(id_of)"
  call books-read-back GET "/books/$id" "" 200 "$isbn"
  call books-list GET /books "" 200 "$isbn"
  call books-duplicate-isbn POST /books "{\"isbn\":\"$isbn\",\"title\":\"Again\",\"author\":\"pstack\"}" 409 "already exists"
  call books-bad-check-digit POST /books "{\"isbn\":\"$bad\",\"title\":\"Bad\",\"author\":\"pstack\"}" 400 "check digit"
  call books-blank-title POST /books "{\"isbn\":\"$(isbn13 "979${SEED}2")\",\"title\":\" \",\"author\":\"pstack\"}" 400 "title is required"
  call books-unknown GET /books/999999999 "" 404 "not found"
  finish books
}

members() {
  local email id
  begin members
  email="ana-$RUN_ID@library.test"
  call members-join POST /members "{\"name\":\"Ana $RUN_ID\",\"email\":\"$email\"}" 201 "\"email\":\"$email\""
  id="$(id_of)"
  call members-read-back GET "/members/$id" "" 200 "$email"
  call members-duplicate-email POST /members "{\"name\":\"Ana again\",\"email\":\"ANA-$RUN_ID@LIBRARY.TEST\"}" 409 "already exists"
  call members-bad-email POST /members "{\"name\":\"Bo\",\"email\":\"bo\"}" 400 "email must look like"
  call members-unknown GET /members/999999999 "" 404 "not found"
  finish members
}

loans() {
  local member b1 b2 b3 b4 loan n
  begin loans
  call loans-setup-member POST /members "{\"name\":\"Loan $RUN_ID\",\"email\":\"loan-$RUN_ID@library.test\"}" 201
  member="$(id_of)"
  for n in 3 4 5 6; do
    call "loans-setup-book-$n" POST /books "{\"isbn\":\"$(isbn13 "979${SEED}$n")\",\"title\":\"Loan book $n $RUN_ID\",\"author\":\"pstack\"}" 201
    eval "b$((n - 2))=\"$(id_of)\""
  done
  call loans-lend POST /loans "{\"bookId\":$b1,\"memberId\":$member}" 201 '"active":true'
  loan="$(id_of)"
  call loans-book-already-on-loan POST /loans "{\"bookId\":$b1,\"memberId\":$member}" 409 "book is already on loan"
  call loans-return POST "/loans/$loan/return" "{}" 200 '"active":false'
  call loans-return-twice POST "/loans/$loan/return" "{}" 409 "already returned"
  call loans-lend-again POST /loans "{\"bookId\":$b1,\"memberId\":$member}" 201 '"active":true'
  call loans-lend-second POST /loans "{\"bookId\":$b2,\"memberId\":$member}" 201
  call loans-lend-third POST /loans "{\"bookId\":$b3,\"memberId\":$member}" 201
  call loans-fourth-rejected POST /loans "{\"bookId\":$b4,\"memberId\":$member}" 409 "3 active loans"
  call loans-unknown-book POST /loans "{\"bookId\":999999999,\"memberId\":$member}" 404 "not found"
  call loans-list GET /loans "" 200 "\"memberId\":$member"
  finish loans
}

target="${1:-all}"
case "$target" in
  doctor) doctor ;;
  books) doctor; books ;;
  members) doctor; members ;;
  loans) doctor; loans ;;
  all) doctor; books; members; loans ;;
  *) fail "usage: scripts/verify.sh [doctor|books|members|loans|all]" ;;
esac
[ "$TOTAL_FAILED" -eq 0 ] || fail "$TOTAL_FAILED verification steps failed"
