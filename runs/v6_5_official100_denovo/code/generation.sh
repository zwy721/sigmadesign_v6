#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e "$R/STATE.json"
exec 9>"$R/tmp/generation.lock"
flock -n 9
exec "$PY" -B -u "$R/code/resume5.py" >"$R/logs/generation.log" 2>&1
