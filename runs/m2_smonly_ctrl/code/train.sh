set -eu
source runs/m2_smonly_ctrl/code/env.sh
test -f SPLIT_AUDIT.json
test ! -e DECISION_LOCK.json
tmux new-session -d -s m2_smonly_ctrl "cd '$V6'; source runs/m2_smonly_ctrl/code/env.sh; '$PY' -Bu code/supervise.py >> .work/supervise.log 2>&1"
