#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -s GATE0.json
if ! tmux has-session -t '=m34_redock' 2>/dev/null && ! test -f .work/eval/redock_done.json; then
    tmux new-session -d -s m34_redock -c "$R" 'source code/env.sh && "$PY" -Bu code/redock.py >>.work/logs/redock.recovery 2>&1'
fi
