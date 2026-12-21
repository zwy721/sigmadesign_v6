#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/run.lock"
flock -n 9
test ! -e STOP.json
test -s GENERATION_LOCK.json
test -s "$BIG/released.json"
unset PANEL
export CUDA_VISIBLE_DEVICES=""
"$PY" -B -u code/post.py 2>&1 | tee -a logs/score.log
