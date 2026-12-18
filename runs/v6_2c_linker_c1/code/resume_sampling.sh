#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export OUT="$BIG/sampler_replay"
test ! -e "$OUT"
test ! -e "$JOB/RESULTS_C1.json"
test "$CUDA_VISIBLE_DEVICES" = 4
test -f "$JOB/incident_3d/STATE.json"
mkdir "$OUT"
exec >"$BIG/sampling_replay.log" 2>&1
finish() {
    code=$?
    trap - EXIT
    set +e
    cd "$JOB"
    printf '%s\n' "$code" > EXIT_CODE
    nvidia-smi -i 4 --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv > GPU_AFTER.csv
    nvidia-smi -i 4 --query-compute-apps=pid,gpu_uuid,used_memory --format=csv > PROCESSES_AFTER.csv
    find code incident_3d -type f -print0 | sort -z | xargs -0 sha256sum > ARTIFACTS.sha256
    find . -maxdepth 1 -type f ! -name ARTIFACTS.sha256 -print0 | sort -z | xargs -0 sha256sum >> ARTIFACTS.sha256
    sha256sum --quiet -c ARTIFACTS.sha256 || exit 2
    exit "$code"
}
trap finish EXIT
"$PY" -B -u "$JOB/code/lock_gpu.py"
"$PY" -B -u "$JOB/code/resume_sampling.py"
