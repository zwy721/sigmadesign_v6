#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
test "$CUDA_VISIBLE_DEVICES" = 4
test -e "$JOB/diagnostic_incident/STATE.json"
test ! -e "$JOB/RESULTS_C1B.json"
export OUT="$BIG/acceptance"
mkdir "$OUT"
exec >"$BIG/acceptance.log" 2>&1
mkdir "$BIG/diagnostic_incident"
for name in C1 C1b; do
    for mode in normal null shuffled; do
        mv "$BIG/${name}_${mode}.npz" "$BIG/diagnostic_incident/"
    done
done
for f in EXIT_CODE PROCESSES_AFTER.csv GPU_AFTER.csv POCKET_CI.json; do
    cmp "$JOB/$f" "$JOB/diagnostic_incident/$f"
    mv -f "$JOB/$f" "$JOB/diagnostic_incident/$f"
done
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
"$PY" -B -u "$JOB/code/accept_c1b.py"
