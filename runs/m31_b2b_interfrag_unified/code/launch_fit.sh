#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m31_fit -c "$R" 'bash code/fit.sh >>logs/fit.log 2>&1'
