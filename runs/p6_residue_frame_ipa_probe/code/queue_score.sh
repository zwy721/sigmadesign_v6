#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s p6_score_cpu -c "$R" 'bash code/await_replay.sh >>logs/score.log 2>&1'
