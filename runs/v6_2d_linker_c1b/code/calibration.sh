#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
test "$CUDA_VISIBLE_DEVICES" = 4
test -e "$JOB/phase1_incident/STATE.json"
export OUT="$BIG/calibration"
test ! -e "$JOB/PHASE1_CALIBRATION_32.json"
mkdir "$OUT"
exec > "$BIG/calibration.log" 2>&1
finish() {
    code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$JOB/PHASE1_EXIT_CODE"
    nvidia-smi -i 4 --query-compute-apps=pid,gpu_uuid,used_memory --format=csv > "$JOB/PHASE1_PROCESSES_AFTER.csv"
    if test -f "$JOB/DEVICE.json"; then cp "$JOB/DEVICE.json" "$JOB/PHASE1_DEVICE.json"; fi
    exit "$code"
}
trap finish EXIT
"$PY" -B -u "$JOB/code/lock_gpu.py"
"$PY" -B -u "$JOB/code/phase1.py"
