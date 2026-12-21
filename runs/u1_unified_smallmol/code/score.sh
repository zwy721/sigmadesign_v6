#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
exec 9>"$BIG/scoring.lock"
flock -n 9
exec 8>"$BIG/run.lock"
flock 8
test ! -e STOP.json
test -s GENERATION_LOCK.json
test ! -e SCORING.json
"$PY" -B -u code/score.py >>logs/scoring.log 2>&1
