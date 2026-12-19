#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e "$R/STOP.json"
test -s "$R/FROZEN_AFTER.json"
test ! -e "$R/FINAL_AUDIT.json"
"$PY" -B -u "$R/code/merge6b.py" >>"$R/logs/merge.log" 2>&1
"$PY" -B -u "$R/code/score6b.py" >>"$R/logs/score.log" 2>&1
