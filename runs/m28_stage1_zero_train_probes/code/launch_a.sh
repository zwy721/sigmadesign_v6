#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m28_a -c "$R" 'bash code/a.sh >>logs/a.log 2>&1'
