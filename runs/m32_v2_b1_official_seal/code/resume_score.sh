#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ "${1:-}" != "run" ]]; then
    tmux new-session -d -s m32_vina_resume -c "$R" "bash code/resume_score.sh run >>logs/resume.log 2>&1"
    exit
fi
unset PANEL M25_WORKER GATE_ONLY TEST_ARM PB_MODE
export CUDA_VISIBLE_DEVICES=""
exec 7>"$BIG/vina_retry.lock"
flock -n 7
if test -e STOP.json; then
    PYTHONPATH="" "$(dirname "$PY")"/../../vina_work/bin/python -Bu code/verify_prep.py
    "$PY" -B - <<'PY'
from safety import *
doc=read('VINA_PREP_INCIDENT.json')
fixed(R/'STOP.json',doc['stop'])
fixed(TMP/'scoring/plan.json',doc['plan'])
check(doc['tag']=='U00094' and doc['slots']==['B_B1_NN_D2:74'] and not (TMP/'stop_meeko.json').exists(),'incident')
(R/'STOP.json').rename(TMP/'stop_meeko.json')
PY
fi
if ! test -s SCORING.json; then
    "$PY" -Bu code/scoring.py >>logs/scoring.log 2>&1
fi
flock "$BIG/score.lock" true
bash code/wait_score.sh >>logs/stages.log 2>&1
