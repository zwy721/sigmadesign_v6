#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m28_cpu -c "$R" 'bash code/score.sh >>logs/score.log 2>&1'
