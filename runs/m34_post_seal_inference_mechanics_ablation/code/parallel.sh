#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -s GATE0.json
test -s .work/blind/legacy.json
for task in rank redock score_cd extra; do
    if ! tmux has-session -t "=m34_$task" 2>/dev/null; then
        tmux new-session -d -s "m34_$task" -c "$R" "source code/env.sh && '$PY' -Bu code/$task.py >>.work/logs/$task.live 2>&1"
    fi
done
