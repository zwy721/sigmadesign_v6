#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" == 1 && "$1" == --diagnose-only ]]; then exec bash "$(dirname "$0")/diagnose.sh"; fi
test "$#" == 0
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p1.lock"
flock -n 9
test ! -f OVERFIT_P1.json
unset P1_SECONDARY
if [[ ! -f CONFIG.json ]]; then
    "$PY" -B -u code/audit.py 2>&1 | tee -a logs/audit.log
fi
"$PY" -B -u code/execute.py 2>&1 | tee -a logs/gpu.log
