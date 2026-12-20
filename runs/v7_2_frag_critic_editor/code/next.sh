#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env72.sh"
exec >>"$R/logs/next.log" 2>&1
test ! -e "$R/STOP.json"
test ! -e "$R/DONE_2_gpu.json"
cd "$R"
sha256sum --quiet -c NEXT_CODE.sha256
echo "Waiting for first leg. $(date -Is)"
while test ! -f DONE_1a.json; do
    test ! -f STOP.json
    if grep -q '"status": "INCIDENT"' STATE.json; then exit 1; fi
    sleep 15
done
test -s "$BIG/resume.pt"
for stage in 1.5 1 2_gpu; do
    if test -f "DONE_$stage.json"; then continue; fi
    test ! -e STOP.json
    for n in $(seq 1 30); do
        test -e "$CACHE_ROOT/.gpu_locks/gpu_4.lock" || break
        sleep 2
    done
    sha256sum --quiet -c NEXT_CODE.sha256
    CUDA_VISIBLE_DEVICES=4 "$PY" -B -u "$R/code/next72.py" "$stage"
    test -s "DONE_$stage.json"
done
