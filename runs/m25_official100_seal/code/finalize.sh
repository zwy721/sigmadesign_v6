#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset PANEL M25_WORKER GATE_ONLY TEST_ARM
export CUDA_VISIBLE_DEVICES=""
exec 8>"$BIG/finalize.lock"
flock -n 8
while [[ ! -s WORLD_CHECK.json || ! -s SCORING.json ]]; do
    if test -e STOP.json; then exit 1; fi
    sleep 5
done
test ! -e STOP.json
exec 9>"$BIG/run.lock"
flock 9
{
    "$PY" -B -u code/estimate.py
    "$PY" -B -u code/finish.py
    sha256sum --quiet -c ARTIFACTS.sha256
} 2>&1 | tee -a logs/finish.log
