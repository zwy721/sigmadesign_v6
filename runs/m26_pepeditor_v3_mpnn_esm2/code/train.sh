#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e DECISION_LOCK.json
test ! -e STOP.json
test -e SPLIT_AUDIT.json
test -e RECEPTORS.json
tmux new-session -d -s m26_v3 -c "$R" "bash code/dual.sh >>logs/dual.log 2>&1"
tmux list-panes -t m26_v3 -F '#{session_name} #{pane_pid}'
