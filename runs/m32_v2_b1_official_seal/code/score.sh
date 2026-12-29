#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test ! -e FINAL_CHECKS.json
tmux new-session -d -s m32_cpu -c "$R" "bash code/wait_score.sh >>logs/stages.log 2>&1"
