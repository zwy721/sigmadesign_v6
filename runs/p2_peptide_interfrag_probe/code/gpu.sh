#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p2.lock"
flock -n 9
test ! -f OVERFIT_P2.json
unset P2_SECONDARY
if [[ ! -s "$BIG/plan.json" ]]; then
    "$PY" -B -u code/prepare_p2.py 2>&1 | tee -a logs/audit.log
fi
"$PY" -B -u code/run_p2.py 2>&1 | tee -a logs/gpu.log
