#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
exec 8>"$BIG/eval.lock"
flock -n 8
exec 9>>"$BIG/m1.lock"
echo "M1 eval waiting for exclusive run lock, no evaluation device or data opened"
flock 9
test -s DECISION_LOCK.json
test -s GATE0_M1.json
test -s "$BIG/best_m1_unified.pt"
test ! -e STOP.json
# An unrelated process can acquire a device without using our shared lease.
# Exit that CUDA context and let a fresh process discover another free UUID.
run_shard() {
    local task="$1" log="logs/$1.log" n
    for n in 1 2 3; do
        if "$PY" -B -u code/eval_gpu.py "$task" >>"$log" 2>&1; then return 0; fi
        if test -e STOP.json || ! tail -1 "$log" | grep -qx 'safety.Stop: GPU ownership lost'; then return 1; fi
        echo "M1 $task lost exclusive GPU, attempt $n" >>"$log"
        sleep 5
    done
    return 1
}
pids=()
for task in shard0 shard1 shard2; do
    run_shard "$task" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
exit "$rc"
