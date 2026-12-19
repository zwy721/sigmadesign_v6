#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$R/logs" "$R/tmp"
test ! -e "$R/STOP.json" && test ! -e "$R/FINAL_AUDIT.json" || exit 2
exec "$PY" -B -u "$R/code/launch6b.py" >>"$R/logs/controller.log" 2>&1
