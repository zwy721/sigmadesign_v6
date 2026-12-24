#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 7>>.work/retry.lock
flock -n 7
guarded(){
    local pid log="logs/shard$1.log"
    pid=$(grep -F '"stage": "CUDA_CHECK"' "$log" |tail -1|sed -E 's/.*"pid": ([0-9]+),.*/\1/')
    while kill -0 "$pid" 2>/dev/null;do sleep 10;done
    test ! -e STOP.json
    if test -e ".work/shard$1.done";then return 0;fi
    CUDA_VISIBLE_DEVICES="$((5+$1))" "$PY" -B -u code/eval_gpu.py "$1" >>"$log" 2>&1
}
pids=()
for n in 1 2 0; do guarded "$n" & pids+=("$!");done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
test "$rc" = 0
exec 8>>.work/blind.lock
flock 8
test ! -e STOP.json
if [[ ! -s VALIDATION.json ]]; then bash code/report.sh >>logs/finish.log 2>&1;fi
