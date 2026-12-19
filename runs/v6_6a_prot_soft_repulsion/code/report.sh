#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e "$R/STOP.json"
test -s "$R/INTERPRETATION.json"
test ! -e "$R/FINAL_AUDIT.json"
"$PY" -B -u "$R/code/report6.py"
"$PY" -B -u "$R/code/audit6.py"
