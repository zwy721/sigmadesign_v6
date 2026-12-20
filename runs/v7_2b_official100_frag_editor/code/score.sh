#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -z "$CUDA_VISIBLE_DEVICES"
test -e "$R/DONE_1.json"
test ! -e "$R/STOP.json"
test ! -e "$R/ERROR.json"
test ! -e "$R/DONE_2.json"
export BLIND=0
exec "$PY" -B -u "$R/code/score_entry.py" >>"$R/logs/scoring.log" 2>&1
