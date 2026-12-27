#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m28_b_diag -c "$R" 'bash code/diag.sh >>logs/diag.log 2>&1'
