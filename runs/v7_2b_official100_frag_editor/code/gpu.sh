#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -L "$BIG"
test ! -e "$R/STOP.json"
test ! -e "$R/ERROR.json"
test ! -e "$R/DECISION_LOCK.json"
mkdir -p "$BIG/tmp" "$R/logs"
export CUDA_VISIBLE_DEVICES=GPU-82c895ff-d3e8-d420-8ea8-a23ee0ba63ff BLIND=1
exec "$PY" -B -u "$R/code/launch.py" >>"$R/logs/gpu.log" 2>&1
