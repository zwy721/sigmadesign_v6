#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e .work/READY.json
tmux new-session -d -s m34_after -c "$R" 'source code/env.sh && "$PY" -Bu code/after.py >>.work/logs/after 2>&1'
tmux list-sessions -F '#{session_name}' | grep '^m34_'
