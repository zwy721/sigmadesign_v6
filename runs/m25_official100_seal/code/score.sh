#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test ! -e WORLD_CHECK.json
tmux new-session -d -s m25_seal100_cpu -c "$R" "bash code/wait_score.sh"
