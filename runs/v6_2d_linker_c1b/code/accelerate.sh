#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
test "$CUDA_VISIBLE_DEVICES" = 4
test ! -e "$JOB/EXIT_CODE"
test ! -e "$JOB/RESULTS_C1B.json"
export OUT="$BIG/decision_fast"
test ! -e "$OUT"
mkdir "$JOB/acceleration"
exec > "$BIG/acceleration.log" 2>&1
set +e
"$PY" -B -u "$JOB/code/accelerate.py"
code=$?
set -e
if test -e "$JOB/acceleration/JOINED"; then
    printf '%s\n' "$code" > "$JOB/EXIT_CODE"
    nvidia-smi -i 4 --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > "$JOB/GPU_AFTER.csv"
    nvidia-smi -i 4 --query-compute-apps=pid,gpu_uuid,used_memory --format=csv > "$JOB/PROCESSES_AFTER.csv"
else
    printf '%s\n' "$code" > "$JOB/acceleration/PROBE_EXIT_CODE"
fi
exit "$code"
