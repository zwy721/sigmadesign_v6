#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/training.lock"
flock -n 9
test ! -e DECISION_LOCK.json
test ! -e STOP.json
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while ! test -f ESM2_STATUS.json; do
    test ! -e STOP.json
    tmux has-session -t m26_cpu || exit 1
    sleep 10
done
"$PY" -B -u code/decision26.py config
for phase in gate fit; do
    CUDA_VISIBLE_DEVICES=0 "$PY" -B -u code/fit26.py V3a "$phase" >>logs/V3a.log 2>&1 &
    first=$!
    CUDA_VISIBLE_DEVICES=1 "$PY" -B -u code/fit26.py V3b "$phase" >>logs/V3b.log 2>&1 &
    second=$!
    err=0
    wait "$first" || err=1
    wait "$second" || err=1
    [[ $err == 0 ]] || exit 1
    if [[ $phase == gate ]]; then "$PY" -B -u code/decision26.py gate; fi
done
"$PY" -B -u code/decision26.py lock
