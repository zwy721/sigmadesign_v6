#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
sha256sum -c --quiet BLIND_START.sha256
test -s GATE0.json
test -s BLIND_CODE_LOCK.json
test -s DECISION_LOCK.json || tmux has-session -t '=m29_b1_267'
tmux new-session -d -s m29_accept_267 -c "$R" 'bash code/eval.sh >>logs/accept.log 2>&1'
