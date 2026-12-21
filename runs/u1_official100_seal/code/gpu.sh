#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/run.lock"
flock -n 9
test ! -e STOP.json
unset PANEL
"$PY" -B -u code/launch.py 2>&1 | tee -a logs/gpu.log
