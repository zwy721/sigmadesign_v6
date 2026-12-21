#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p0.lock"
flock -n 9
if [[ ! -f CONFIG.json ]]; then
    for attempt in {1..120}; do
        if [[ $(find "$BIG" -maxdepth 1 -name "pair??.pt" -type f | wc -l) == 30 ]]; then break; fi
        sleep 2
    done
    "$PY" -B -u code/register.py 2>&1 | tee -a logs/register.log
fi
test -f CONFIG.json
test ! -f OVERFIT_PROBE.json
"$PY" -B -u code/probe.py 2>&1 | tee -a logs/gpu.log
