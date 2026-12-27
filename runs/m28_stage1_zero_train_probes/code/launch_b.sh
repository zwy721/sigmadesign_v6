#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m28_b -c "$R" 'bash code/b.sh >>logs/b.log 2>&1'
