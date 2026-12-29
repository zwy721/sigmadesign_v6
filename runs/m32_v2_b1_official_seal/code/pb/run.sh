#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export PB_MODE=launch PYTHONPATH="$R/code/pb:$PYTHONPATH"
unset PANEL M25_WORKER GATE_ONLY TEST_ARM
exec 9>"$BIG/run.lock"
flock 9
test ! -e STOP.json
test -s CASE_INDEX.json
test -s "$BIG/cd_released.json"
"$PY" -Bu code/pb/launch32.py 2>&1 | tee -a logs/pb_gpu.log
