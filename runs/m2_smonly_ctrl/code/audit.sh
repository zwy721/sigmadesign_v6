set -eu
source runs/m2_smonly_ctrl/code/env.sh
tmux new-session -d -s m2_smonly_ctrl_audit "cd '$V6'; source runs/m2_smonly_ctrl/code/env.sh; '$PY' -Bu code/preflight.py > .work/audit.log 2>&1"
