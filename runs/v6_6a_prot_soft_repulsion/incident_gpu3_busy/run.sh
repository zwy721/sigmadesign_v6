#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=3
mkdir -p "$R/tmp" "$R/logs"
test ! -e "$R/STOP.json" && test ! -e "$R/STAGE1.jsonl" || exit 2
exec "$PY" -B -u "$R/code/gpu6.py" >"$R/logs/gpu.log" 2>&1
