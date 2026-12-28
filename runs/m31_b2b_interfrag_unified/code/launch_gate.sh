#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m31_gate -c "$R" 'bash code/gate.sh >>logs/gate.log 2>&1'
