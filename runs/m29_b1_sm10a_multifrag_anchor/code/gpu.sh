#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
test -s CODE_LOCK.json
sha256sum --quiet -c START267.sha256
test ! -f DECISION_LOCK.json
tmux new-session -d -s m29_b1_267 -c "$R" 'bash code/run.sh >>logs/train267.log 2>&1'
