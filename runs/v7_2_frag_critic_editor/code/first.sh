#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env72.sh"
test ! -e "$R/STOP.json"
test ! -e "$R/DONE_1a.json"
test ! -L "$BIG"
mkdir -p "$BIG/tmp" "$R/logs"
export CUDA_VISIBLE_DEVICES=4
exec "$PY" -B -u "$R/code/first72.py" >>"$R/logs/first.log" 2>&1
