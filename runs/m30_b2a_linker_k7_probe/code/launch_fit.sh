#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m30_fit4 -c "$R" 'bash code/fit.sh >>logs/fit4.log 2>&1'
