#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 8>"$BIG/eval.lock"
flock -n 8
exec 9>"$BIG/training.lock"
flock 9
test ! -e STOP.json
test -s DECISION_LOCK.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
restart(){
    local gpu=$1 script=$2 log=logs/$2.$1.log retry
    for retry in 1 2 3; do
        test ! -e STOP.json
        if CUDA_VISIBLE_DEVICES="$gpu" "$PY" -B -u "code/$script.py" "$gpu" >>"$log" 2>&1; then return 0; fi
        test ! -e STOP.json
        if ! tail -45 "$log"|grep -qi 'out of memory';then return 1;fi
        "$PY" -B -c 'import safety as s;s.PHASE="blind";from support import recovery;recovery("restart same single-example evaluation after OOM",shard=s.sys.argv[1])' "$gpu"
        sleep 30
    done
    return 1
}
if ! test -s .work/blind/manifest.json || ! grep -q '"decision"' ESM2_STATUS.json; then restart 2 panel26; fi
pids=()
for shard in 0 1 2; do
    if ! test -s ".work/shard$shard.done"; then
        restart "$shard" replay26 &
        pids+=("$!")
    fi
done
err=0
for pid in "${pids[@]}";do wait "$pid" || err=1;done
[[ $err == 0 ]]
test ! -e STOP.json
"$PY" -B -u code/score26.py
