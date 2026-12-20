#!/bin/bash
# Acquire the same job lock after the existing GPU run exits. No CUDA initialization here.
source "$(dirname "$0")/env7.sh"
exec >>"$R/post.log" 2>&1
exec 8<>"$R/tmp_run.log"
flock 8
[[ -z "$CUDA_VISIBLE_DEVICES" && ! -e "$R/STOP.json" && -f "$R/PAIRED_GPU_DONE.json" ]]
if [[ ! -f "$R/STAGE3_DONE.json" ]]; then
    "$PY" -u -B "$R/code/score7.py"
    "$PY" -u -B "$R/code/report7.py"
fi
"$PY" -u -B "$R/code/archive7.py"
cd "$R"
sha256sum -c ARTIFACTS.sha256
