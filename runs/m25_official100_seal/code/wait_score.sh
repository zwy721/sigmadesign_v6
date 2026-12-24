#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset PANEL M25_WORKER GATE_ONLY TEST_ARM
exec 8>"$BIG/score.lock"
flock -n 8
while [[ ! -s "$BIG/released.json" || ! -s GENERATION_LOCK.json ]]; do
    if test -e STOP.json; then exit 1; fi
    sleep 3
done
test ! -e STOP.json
exec 9>"$BIG/run.lock"
flock 9
export CUDA_VISIBLE_DEVICES=""
mkdir -p cases
"$PY" -B -u code/post.py 2>&1 | tee -a logs/score.log
