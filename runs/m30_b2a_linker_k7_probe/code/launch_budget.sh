#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m30_budget4 -c "$R" 'bash code/budget.sh >>logs/budget4.log 2>&1'
