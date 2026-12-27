#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s p6_frames_123 -c "$R" 'bash code/fit.sh >>logs/controller.log 2>&1'
