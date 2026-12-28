#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m31_resume -c "$R" 'bash code/resume.sh >>logs/fit.log 2>&1'
