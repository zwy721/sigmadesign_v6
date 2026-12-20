#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -L "$BIG"
test ! -e "$R/STOP.json"
test ! -e "$R/ERROR.json"
test ! -e "$R/DECISION_LOCK.json"
mkdir -p "$BIG/tmp" "$R/logs"
export BLIND=1
exec "$PY" -B -u "$R/code/infer.py" >>"$R/logs/gpu.log" 2>&1
