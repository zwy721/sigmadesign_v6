#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m28_resume -c "$R" 'bash code/resume.sh >>logs/resume.log 2>&1'
