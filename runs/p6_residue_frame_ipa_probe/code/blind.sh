#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s p6_blind_123 -c "$R" 'bash code/replay.sh >>logs/blind.log 2>&1'
