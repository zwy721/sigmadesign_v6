#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/m1.lock"
flock -n 9
test ! -e STOP.json
if [[ ! -s SPLIT_AUDIT.json ]]; then
    "$PY" -B -u code/audit_m1.py 2>&1 | tee -a logs/audit.log
fi
test -s SPLIT_AUDIT.json
test ! -e STOP.json
"$PY" -B -u code/launch.py 2>&1 | tee -a logs/gpu.log
