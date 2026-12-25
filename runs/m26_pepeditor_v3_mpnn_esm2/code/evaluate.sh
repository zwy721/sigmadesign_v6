#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test ! -e SCORING.json
test -s GATE0_M26.json
tmux new-session -d -s m26_eval -c "$R" "bash code/final26.sh >>logs/eval.log 2>&1"
tmux list-panes -t m26_eval -F '#{session_name} #{pane_pid}'
