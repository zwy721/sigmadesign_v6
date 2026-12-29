#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test -s GENERATION_LOCK.json
if [[ "${1:-}" != run ]]; then
    tmux new-session -d -s m32_pb_cpu -c "$R" "bash code/pb_finish.sh run >>logs/pb_finish.log 2>&1"
    exit
fi
exec 8>"$BIG/score.lock"
flock -n 8
export PB_MODE=score PYTHONPATH="$R/code/pb:$PYTHONPATH" CUDA_VISIBLE_DEVICES=""
"$PY" -Bu code/pb/repair32.py
"$PY" -Bu code/pb/score32.py
"$PY" -Bu code/pb/tables32.py
