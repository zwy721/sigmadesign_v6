#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu3.lock"
flock -n 9
[[ "$CUDA_VISIBLE_DEVICES" == 3 && ! -e "$R/train.jsonl" && ! -e "$R/RESULTS.json" ]]
[[ ! -L "$R" && ! -L "$BIG" && ! -e "$BIG/latest.pt" && ! -e "$BIG/best_decoration_v15.pt" ]]
mkdir -p "$BIG"
if [[ ! -d "$SIGMADOCK_CACHE" ]]; then
    cp -R "$FINAL/igso_cache" "$SIGMADOCK_CACHE"
fi
rc=0
"$PY" -B -u "$R/code/train_v15.py" >>"$R/logs/job.log" 2>&1 || rc=$?
"$PY" -B "$R/code/finish.py" "$rc" 2>"$R/tmp/seal_error.log"
exit "$rc"
