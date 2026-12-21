#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/run.lock"
flock 9
test ! -e STOP.json
test -s DECISION_LOCK.json
test ! -e GENERATION_LOCK.json
"$PY" -B -u code/evaluate.py >>logs/evaluate.log 2>&1
