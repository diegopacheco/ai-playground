#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
use_java
cd "$ROOT"
mvn -q -B package -DskipTests
echo "built $JAR"
