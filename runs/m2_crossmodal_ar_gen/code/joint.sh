#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test ! -e DECISION_LOCK.json
test -s SPLIT_AUDIT.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m2_joint -c "$PWD" 'bash code/parallel.sh >>logs/joint.log 2>&1'
