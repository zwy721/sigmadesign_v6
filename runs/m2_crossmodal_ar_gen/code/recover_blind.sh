#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s DECISION_LOCK.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m2_recover -c "$PWD" 'bash code/retry.sh >>logs/retry.log 2>&1'
