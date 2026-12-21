#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/run.lock"
flock -n 9
test ! -e STOP.json
test ! -e DECISION_LOCK.json
while true; do
    code=0
    "$PY" -B -u code/runtime.py >>logs/train.log 2>&1 || code=$?
    if [[ "$code" != 75 ]]; then exit "$code"; fi
done
