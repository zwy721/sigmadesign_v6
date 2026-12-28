#!/usr/bin/env bash
# CPU-only verification and rebuild from the selected run's local score journals.
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/accept.lock"
flock -n 9
test -s DECISION_LOCK.json
sha256sum --quiet -c START267.sha256 BLIND_START.sha256 ACCEPTANCE.sha256
sha256sum --quiet -c "$V6/runs/m28_stage1_zero_train_probes/code/upstream.sha256"
export PYTHONPATH="$R/code:$H/code:$V6/runs/m28_stage1_zero_train_probes/code:$V6/runs/m27_pb428_diag_5min/code:$V6/runs/m26_pb428_docking_bench/code:$V6/runs/m25_surgical_polish/code:$PYTHONPATH"
"$PY" -Bu code/vina_status29.py
if ! test -s PB_MISSING_AUDIT.json; then "$PY" -Bu code/pb_audit29.py; fi
if ! test -s PB_BASELINE_AUDIT.json; then "$PY" -Bu code/pb_baseline29.py; fi
if ! test -s .work/legacy_summary/SUMMARY_B1.csv; then "$PY" -Bu code/report29.py; fi
"$PY" -Bu code/finiteness29.py
sha256sum --quiet -c ARTIFACTS.sha256
