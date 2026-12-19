#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -f "$R/STOP.json"
test ! -f "$R/FINAL_AUDIT.json"
test -s "$R/SCORE_DONE.json"
if [ ! -s "$R/CASE_INDEX.json" ]; then
    "$PY" -B -u "$R/code/stats6b.py" >>"$R/logs/stats.log" 2>&1
fi
test -s "$R/INTERPRETATION.json"
"$PY" -B -u "$R/code/report6b.py"
"$PY" -B -u "$R/code/audit6b.py"
