#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m28_extra -c "$R" 'bash code/extra.sh >>logs/extra.log 2>&1'
