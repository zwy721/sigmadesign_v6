#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset PANEL M25_WORKER GATE_ONLY TEST_ARM PB_MODE
export CUDA_VISIBLE_DEVICES=""
exec 8>"$BIG/score.lock"
flock -n 8
while [[ ! -s "$BIG/released.json" || ! -s GENERATION_LOCK.json ]]; do
    if test -e STOP.json; then exit 1; fi
    sleep 5
done
exec 9>"$BIG/run.lock"
flock 9
test ! -e STOP.json
"$PY" -B -c 'from locked import *;d=sealed();fixed(R/"GENERATION_LOCK_CD100.json",d["cd_sha"]);fixed(R/"GENERATION_LOCK_PB308.json",d["pb_sha"]);fixed(R/"CASE_INDEX.json",d["cases_sha"]);status("CPU_START")'
run_phase() {
    local source_file="$1"
    local receipt="$2"
    if ! test -s "$receipt"; then
        echo "$(date -Iseconds) $source_file"
        "$PY" -Bu "code/$source_file.py" >>"logs/${source_file##*/}.log" 2>&1
        test -s "$receipt"
    fi
}
( run_phase scoring SCORING.json ) &
vina_pid=$!
( run_phase check22 PB22_AUDIT.json ) &
dock_pid=$!
(
    export PB_MODE=score PYTHONPATH="$R/code/pb:$PYTHONPATH"
    if ! test -s "$BIG/pb/redock.json"; then
        if ! test -s "$BIG/pb/receptors.json"; then
            "$PY" -Bu code/pb/score32.py >>logs/score32.log 2>&1 || test -s "$BIG/pb/receptors.json"
        fi
        if ! test -s "$BIG/pb/parser.json"; then
            "$PY" -Bu code/pb/compat.py >>logs/compat.log 2>&1
        fi
        run_phase pb/repair32 "$BIG/pb/compat_scored.json"
        run_phase pb/score32 "$BIG/pb/redock.json"
    fi
    run_phase pb/tables32 PB_SCORE_AUDIT.json
) &
pb_pid=$!
( run_phase audit GEOMETRY.json ) &
audit_pid=$!
failure=0
for child in "$vina_pid" "$dock_pid" "$audit_pid" "$pb_pid"; do
    wait "$child" || failure=1
done
test "$failure" = 0
run_phase cd_tables SUMMARY_CD100.json
run_phase finish32 FINAL_CHECKS.json
sha256sum --quiet -c ARTIFACTS.sha256
date -Iseconds
