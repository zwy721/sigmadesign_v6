#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -f GATE0_CTRL.json
test -f .work/progress.pt
test ! -e STOP.json
tmux new-session -d -s m2_smonly_eval -c "$R" "bash code/after_train.sh >> .work/logs/eval.log 2>&1"
