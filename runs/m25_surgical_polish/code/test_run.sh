#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
trap 'echo "evaluation exit=$?";date -Is' EXIT
exec 7>>.work/blind.lock
flock -n 7
test ! -e STOP.json
exec 9>>.work/train.lock
exec 8>>.work/bag.lock
echo "Waiting for both verified training jobs";date -Is
flock 9
flock 8
test -s .work/editor_done.json
test -s VAL_BAG.json
test ! -e STOP.json
if [[ ! -s DECISION_LOCK.json ]];then
    CUDA_VISIBLE_DEVICES=5 "$PY" -B -u code/assemble.py
fi
test -s DECISION_LOCK.json
worker(){
    local part="$1" log="logs/shard$1.log" trial
    for trial in 1 2 3;do
        if CUDA_VISIBLE_DEVICES="$((5+part))" "$PY" -B -u code/eval_gpu.py "$part" >>"$log" 2>&1;then return 0;fi
        test ! -e STOP.json
        if ! tail -55 "$log"|grep -qi 'out of memory';then return 1;fi
        "$PY" -B -c 'import safety as s;s.PHASE="blind";from support import recovery;recovery("retry same evaluation slot",shard=s.sys.argv[1])' "$part"
        sleep 40
    done
    return 1
}
pids=()
for i in 0 1 2;do worker "$i" & pids+=("$!");done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
test "$rc" = 0
test ! -e STOP.json
if [[ ! -s SCORING.json ]];then "$PY" -B -u code/scoring_m2.py;fi
