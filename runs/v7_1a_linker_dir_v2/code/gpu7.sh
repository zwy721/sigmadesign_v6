#!/bin/bash
source "$(dirname "$0")/env7.sh"
exec >>"$R/gpu.log" 2>&1
exec 9>"$R/tmp_run.log"
flock -n 9 || exit 1
while [[ ! -e "$R/STOP.json" && ! -e "$R/PAIRED_GPU_DONE.json" ]]; do
    rc=0
    "$PY" -u -B "$R/code/run7.py" || rc=$?
    if [[ $rc -ne 75 ]]; then exit "$rc"; fi
    sleep 3
done
