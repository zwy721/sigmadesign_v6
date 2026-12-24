#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
trap 'echo "joint exit=$?";date -Is' EXIT
exec 9>>.work/train.lock
flock 9
test ! -e STOP.json
test -e .work/warm_done.json
test ! -e DECISION_LOCK.json
arm() {
    local card="$1" log="logs/joint_$1.log"
    for attempt in 1 2 3;do
        test ! -e STOP.json
        if ARM=$((card-5)) CUDA_VISIBLE_DEVICES="$card" "$PY" -B -u code/fit_m2.py train >>"$log" 2>&1; then return 0;fi
        test ! -e STOP.json
        if ! tail -80 "$log" | grep -Eqi 'out of memory|DataLoader worker|connection reset|Socket|broken pipe';then return 1;fi
        "$PY" -B -c 'from batches import recovery;import sys;recovery("worker restart",card=sys.argv[1])' "$card"
        sleep 30
    done
    return 1
}
pids=()
for i in 5 6 7; do arm "$i" & pids+=("$!");done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
test ! -e STOP.json
"$PY" -B -u code/fit_m2.py select
