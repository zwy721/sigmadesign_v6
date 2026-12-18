#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
test "$CUDA_VISIBLE_DEVICES" = 4
test ! -e "$BIG/training.jsonl"
test ! -e "$JOB/RESULTS_C1B.json"
export OUT="$BIG/decision_recheck"
test ! -e "$OUT"
exec >"$BIG/frame_recheck.log" 2>&1
test -f "$JOB/frame_incident/UNIT_TESTS.json"
test "$(cat "$JOB/PHASE1_EXIT_CODE")" = 0
test -s "$JOB/PHASE1_CALIBRATION_32.json"
mkdir "$OUT"
finish() {
    code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$JOB/EXIT_CODE"
    nvidia-smi -i 4 --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > "$JOB/GPU_AFTER.csv"
    nvidia-smi -i 4 --query-compute-apps=pid,gpu_uuid,used_memory --format=csv > "$JOB/PROCESSES_AFTER.csv"
    exit "$code"
}
trap finish EXIT
"$PY" -B -u "$JOB/code/lock_gpu.py"
"$PY" -B -u "$JOB/code/finetune.py"
