#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env72.sh"
cd "$R"
exec >>logs/scoring.log 2>&1
test -z "$CUDA_VISIBLE_DEVICES"
test ! -e STOP.json
sha256sum --quiet -c CPU_CODE.sha256
echo "Waiting for the decision lock. $(date -Is)"
while test ! -f DONE_2_gpu.json; do
    test ! -f STOP.json
    sleep 20
done
test -s DECISION_LOCK.json
sha256sum --quiet -c CPU_CODE.sha256
"$PY" -B -u code/scoring72.py
"$PY" -B -u code/stats72.py
"$PY" -B -u code/archive72.py
