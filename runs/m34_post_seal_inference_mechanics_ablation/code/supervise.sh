#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -s GATE0.json
test ! -e .work/pb_complete.json
if ! tmux has-session -t '=m34_gpu' 2>/dev/null; then
    tmux new-session -d -s m34_gpu -c "$R" 'source code/env.sh && "$PY" -Bu code/supervise.py >>.work/logs/supervisor 2>&1'
fi
