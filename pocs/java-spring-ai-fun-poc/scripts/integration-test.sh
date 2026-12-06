#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
use_java
cd "$ROOT"
mvn -B test-compile failsafe:integration-test failsafe:verify
