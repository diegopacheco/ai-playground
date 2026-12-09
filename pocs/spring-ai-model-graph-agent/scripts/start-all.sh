#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
use_java
cd "$ROOT"
mkdir -p "$LOG_DIR"
if is_up "$APP"; then
  echo "app already up"
else
  if [ ! -f "$JAR" ]; then "$ROOT/scripts/build-backend.sh"; fi
  APP_PORT="$APP" CHECKPOINT_DIR="$RUN_DIR/checkpoints" nohup java -jar "$JAR" > "$LOG_DIR/app.log" 2>&1 &
  echo $! > "$RUN_DIR/app.pid"
  wait_for_port "$APP"
fi
echo "app: $(service_url "$APP")"
echo "api: $(service_url "$APP")/api/taglines"
