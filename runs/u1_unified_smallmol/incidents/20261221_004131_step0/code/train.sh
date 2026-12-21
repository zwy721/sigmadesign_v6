#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/run.lock"
flock -n 9
test ! -e STOP.json
test ! -e DECISION_LOCK.json
exec "$PY" -B -u code/runtime.py >>logs/train.log 2>&1
