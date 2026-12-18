#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/eval.lock"
flock -n 9
[[ ! -e "$R/INFERENCE_DONE.json" && ! -L "$BIG" && ! -L "$R" ]]
mkdir -p "$OUT" "$R/logs"
if [[ ! -d "$SIGMADOCK_CACHE" ]]; then cp -R "$FINAL/igso_cache" "$SIGMADOCK_CACHE"; fi
export CUDA_VISIBLE_DEVICES=4
rc=0
"$PY" -B -u "$R/code/eval_pk.py" >> "$R/logs/eval.log" 2>&1 || rc=$?
nvidia-smi -i 4 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/after.csv"
echo "$rc" > "$R/logs/EXIT_CODE"
exit "$rc"
