#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/accept.lock"
flock -n 9
printf '%s\n' WAIT_SELECTION_267
while ! test -s DECISION_LOCK.json; do
    if ! tmux has-session -t '=m29_b1_267' 2>/dev/null; then
        test -s DECISION_LOCK.json || { echo STOP_NO_DECISION; exit 1; }
    fi
    sleep 20
done
sha256sum -c --quiet START267.sha256
sha256sum -c --quiet BLIND_START.sha256
export PYTHONPATH="$R/code:$H/code:$V6/runs/m28_stage1_zero_train_probes/code:$V6/runs/m27_pb428_diag_5min/code:$V6/runs/m26_pb428_docking_bench/code:$V6/runs/m25_surgical_polish/code:$PYTHONPATH"
sha256sum -c --quiet ACCEPTANCE.sha256
sha256sum -c --quiet "$V6/runs/m28_stage1_zero_train_probes/code/upstream.sha256"
"$PY" -Bu code/post.py
