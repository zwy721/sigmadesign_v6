#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m31_after -c "$R" 'bash code/after.sh >>logs/after.log 2>&1'
