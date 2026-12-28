#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m31_diag4 -c "$R" 'bash code/diagnostic.sh >>logs/diag4.log 2>&1'
