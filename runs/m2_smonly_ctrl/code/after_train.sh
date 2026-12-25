#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 8>.work/evaluation.lock
flock -n 8
unset PANEL M25_WORKER GATE_ONLY TEST_ARM DEV_SCORE
# Only CPU waiting here. No CUDA import or interaction with test inputs before the lock.
while tmux has-session -t =m2_smonly_ctrl 2>/dev/null; do sleep 15; done
test ! -f STOP.json
test -s DECISION_LOCK.json
"$PY" -B - <<'PY'
from safety import *
gate=read('GATE0_CTRL.json')
check(gate['passed'] and read('SPLIT_AUDIT.json')==read(H/'SPLIT_AUDIT.json'),'training audit')
dec=read('DECISION_LOCK.json')
fixed(TMP/'best_smonly_ctrl.pt',dec['sha256'])
fixed(R/'VAL_CURVES.jsonl',dec['curves'])
rows=list(map(json.loads,(R/'VAL_CURVES.jsonl').read_text().splitlines()))
check([r['step'] for r in rows]==list(range(0,14001,2000)),'incomplete training')
eligible=[r for r in rows[1:] if r['sm_ok']]
v=min(eligible or rows[1:], key=lambda r:(r['excess'],r['score'],-r['sm']['hits'],r['ratios']['heads'],-r['step']))
check(v==dec['winner'] and v['sm']['threshold']==dec['threshold']==read('CONFIG.json')['threshold'],'winner')
status('LOCK_CHECKED',winner=v['step'])
PY
if ! test -f DEV_GENERATION_LOCK.json; then "$PY" -Bu code/dev.py; fi
test -s DEV_GENERATION_LOCK.json
if ! test -e GENERATION_LOCK.json; then bash code/seal/generate.sh; fi
test -s .work/seal/released.json
test ! -e STOP.json
if ! test -s WORLD_CHECK.json; then
    (source code/seal/env.sh; "$PY" -Bu code/seal/post.py 2>&1 | tee -a .work/seal/logs/score.log)
fi
test -s WORLD_CHECK.json
test ! -e STOP.json
if ! test -s TEST_DEV_SUMMARY.json; then "$PY" -Bu code/dev_score.py; fi
echo ALL_SCORES_COMPLETE
