#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
profile="$ROOT/.run/chromium"
viewer_pid() {
    local lock pid command
    lock=$(readlink "$profile/SingletonLock") || return 1
    pid=${lock##*-}
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
    command=$(ps -ww -p "$pid" -o command=) || return 1
    [[ "$command" == *"--user-data-dir=$profile "* ]] || return 1
    printf '%s\n' "$pid"
}
