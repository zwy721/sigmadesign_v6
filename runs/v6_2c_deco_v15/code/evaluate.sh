#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu3.lock"
flock -n 9
[[ "$CUDA_VISIBLE_DEVICES" == 3 && -e "$R/train.jsonl" && -e "$BIG/best_decoration_v15.pt" && ! -e "$R/RESULTS.json" ]]
rc=0
"$PY" -B -u "$R/code/evaluate_v15.py" >>"$R/logs/evaluate.log" 2>&1 || rc=$?
"$PY" -B "$R/code/finish.py" "$rc" 2>"$R/tmp/seal_error.log"
exit "$rc"
