#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
trap 'echo "blind exit=$?";date -Is' EXIT
exec 8>>.work/blind.lock
flock -n 8
while [[ ! -s DECISION_LOCK.json ]];do
    test ! -e STOP.json
    sleep 30
done
exec 9>>.work/train.lock
flock 9
test ! -e STOP.json
worker(){
    local part="$1" log="logs/shard$1.log" trial
    for trial in 1 2 3; do
        if CUDA_VISIBLE_DEVICES="$((5+part))" "$PY" -B -u code/eval_gpu.py "$part" >>"$log" 2>&1; then return 0;fi
        test ! -e STOP.json
        if ! tail -50 "$log" |grep -qi 'out of memory';then return 1;fi
        "$PY" -B -c 'import safety as s;s.PHASE="blind"; from batches import recovery;recovery("retry single trajectory after OOM",shard=s.sys.argv[1])' "$part"
        sleep 45
    done
    return 1
}
pids=()
if [[ -s .work/shard0.done && -s .work/shard1.done && -s .work/shard2.done ]]; then
    # Report retry after all shard processes have exited. No CUDA initialization.
    bash code/report.sh
    exit 0
fi
for i in 0 1 2; do worker "$i" & pids+=("$!");done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
bash code/report.sh
