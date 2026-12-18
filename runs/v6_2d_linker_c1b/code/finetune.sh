#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
test "$CUDA_VISIBLE_DEVICES" = 4
test ! -e "$BIG/training.jsonl"
test ! -e "$JOB/RESULTS_C1B.json"
export OUT="$BIG/decision"
test ! -e "$OUT"
exec >"$BIG/finetune.log" 2>&1
# Wait only for our known phase-1 entry, without a CUDA context.
"$PY" -B - <<'PY'
import os,time,json,pathlib
j=pathlib.Path(os.environ['JOB'])
print('Waiting for the verified 32-pair calibration to exit.',flush=True)
for _ in range(900):
    row=json.loads((j/'STATE.json').read_text())
    assert row['stage']==1 and row['phase']!='stopped',row
    if row['phase']=='phase1_complete':
        if (j/'PHASE1_EXIT_CODE').read_text().strip()=='0' and json.loads((j/'PHASE1_DEVICE.json').read_text())['pid']==row['pid']:
            assert str(row['pid']) not in (j/'PHASE1_PROCESSES_AFTER.csv').read_text()
            assert (j/'PHASE1_CALIBRATION_32.json').is_file()
            break
    time.sleep(2)
else:raise TimeoutError('calibration')
PY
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
