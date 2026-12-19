#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -s "$R/FROZEN_AFTER.json"
test ! -e "$R/STOP.json"
test ! -e "$R/FINAL_AUDIT.json"
"$PY" -B -u "$R/code/steps6.py"
"$PY" -B -u "$R/code/cpu6.py" >> "$R/logs/score.log" 2>&1
"$PY" -B -u "$R/code/stat6.py" >> "$R/logs/stat.log" 2>&1
