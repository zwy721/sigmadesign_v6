#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test -e DECISION_LOCK.json
test -e GENERATION_LOCK.json
tmux new-session -d -s m26_report -c "$R" "flock .work/eval.lock bash code/finish.sh >>logs/report.log 2>&1"
tmux list-panes -t m26_report -F '#{session_name} #{pane_pid}'
