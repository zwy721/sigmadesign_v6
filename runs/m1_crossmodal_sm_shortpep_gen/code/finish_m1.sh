#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/env.sh"
exec 7>>.work/continuation.lock
flock -n 7
trap 'echo "M1 runner exit=$?"; date -Is' EXIT
date -Is
(
    exec 8>>.work/eval.lock 9>>.work/m1.lock
    flock -n 8
    flock -n 9
    "$PY" -B -u code/recover_m1.py
)
if [[ ! -s DECISION_LOCK.json ]]; then bash code/gpu.sh; fi
bash code/evaluate.sh
bash code/report.sh
