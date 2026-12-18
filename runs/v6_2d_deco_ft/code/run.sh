#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/job.lock"
flock -n 9
[[ "$CUDA_VISIBLE_DEVICES" == 3 && ! -L "$R" && ! -L "$BIG" ]]
[[ ! -e "$R/train_A.jsonl" && ! -e "$R/train_B.jsonl" && ! -e "$R/RESULTS.json" && ! -e "$BIG/latest_A.pt" && ! -e "$BIG/latest_B.pt" ]]
mkdir -p "$BIG"
if [[ ! -d "$SIGMADOCK_CACHE" ]]; then
    cp -R "$FINAL/igso_cache" "$SIGMADOCK_CACHE"
fi
rc=0
"$PY" -B -u "$R/code/train_ft.py" >>"$R/logs/job.log" 2>&1 || rc=$?
"$PY" -B "$R/code/seal.py" "$rc" 2>"$R/tmp/seal_error.log"
exit "$rc"
